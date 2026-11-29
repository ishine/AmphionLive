# 移植到 vLLM-Omni（第一阶段：调研、设计与可在 CPU 上检查的代码）

目标：像 adventists-ai/sophon-realtime 那样，`vllm serve <模型目录> --omni --deploy-config <yaml>` 一条命令在一张卡上
起整套 AmphionLive-V1。本文是第一阶段的结论：没有用 GPU，没有碰任何服务器。代码在
`model_serving/vllm_omni/`（插件包 `amphionlive_vllm`），CPU 单元测试在 `model_serving/vllm_omni/tests/`。

调研依据（2026-11-27）：sophon-realtime 仓库（tag 1.6.3，`tag/`、`flash/`、`e2e/`），PyPI 上的 `duplexjev-vllm 0.4.0`、
`vllm-omni 0.30.0 / 0.34.0` wheel 源码，GitHub `vllm-project/vllm` v0.30.0 / v0.34.0 的 `vllm/model_executor/models/`，
Hugging Face 上 MiMo-V2.6-Distill-Qwen-9B 的 `config.json` 与权重索引。

## 1. 结论先说

1. **vLLM 原生支持我们的骨干。** `vllm/model_executor/models/qwen3_5.py` 有 `Qwen3_5ForCausalLM` 和
   `Qwen3_5ForConditionalGeneration`（v0.30.0 起就有，v0.34.0 仍在），声明 `IsHybrid`，24 层 gated-delta 走 vLLM 的
   mamba 状态缓存，8 层全注意力走分页 KV；权重按 HF 名字加载，内部把 q/k/v、gate/up、`in_proj_qkv`+`in_proj_z`、
   `in_proj_b`+`in_proj_a` 拼成融合参数。MiMo 的发布版是 `Qwen3_5ForConditionalGeneration`（带视觉塔，权重名
   `model.language_model.*`、`model.visual.*`，`mamba_ssm_dtype: float32`）。我们只包它的 `text_config`，用
   `Qwen3_5ForCausalLM`，视觉塔不加载。
2. **sophon 没有逐帧双工。** 它的 Thinker（DuplexJev，Qwen3-ASR 编码器 + Ultravox 式投影 + LLM）是轮次模型：插件里用
   能量 VAD 切出用户一句话，停顿后在 0.2 / 0.35 / 0.5 / 0.8 / 1.3 / 2.0 s 几个检查点另发一个「这轮说完了吗」的请求读字母概率，
   判定说完后发一个**新请求**，把系统提示词和整段多轮历史（用户语音、助手语音或被打断后的文字）重新渲染一遍，靠前缀缓存
   省掉重复部分。打断也是插件里的能量 VAD，按已播放比例截断历史。所以 sophon 的经验能借的是**插件结构、阶段与连接器、
   一条命令的部署脚本**，借不到逐帧循环。
3. **逐帧双工在 vLLM-Omni 里已有现成先例，比 sophon 更接近我们：`nemotron_voicechat`。** vLLM-Omni 0.30 起的
   「可续请求」（`supports_core_resumable_request=True`）：一个会话就是 Stage 0 上一个长寿的请求，客户端每 80 ms 的
   麦克风块变成一次 append（同一 request id 的流式更新），调度器每次只唤醒它算新增的位置、`max_tokens: 1` 采样一个 token，
   KV 和 mamba 状态在 append 之间保留。NemotronVoiceChat 恰好是「NeMo cache-aware FastConformer + 逐帧通道融合 +
   混合骨干（NemotronH）on vLLM + 逐帧文本 + talker」，和我们几乎同构。PersonaPlex（Moshi，12.5 Hz = 80 ms）、
   MiniCPM-o 4.5、Haru 也用同一机制。**但这些 duplex 部署都只验证到很少的并发**：NemotronVoiceChat 的 duplex yaml 是
   `max_sessions: 1`，注释说 thinker 批处理「Validated at max_num_seqs<=4」。我们要 16 路，这是最大的未知数。
4. sophon 自己也承认它们的轮次版跑在 vLLM-Omni 上比自研引擎慢一点（`e2e/README.md`：「our own engine … is a little
   faster」）。我们当前 Thinker 每步 12–28 ms、远低于 80 ms 预算，瓶颈在 dots talker（见
   `model_serving/benchmarks/h20-rtf-baseline.md`）。**移植的收益是部署形态（一条命令、一张卡、标准接口）和长期维护，
   不是 Thinker 更快；talker 只有在第二阶段把 dots 跨会话批处理做进 vLLM 后才可能更快。**

## 2. sophon-realtime 的结构

| 部分 | 做法 |
| --- | --- |
| 插件 | `tag/plugin/` 一个 pip 包，`pyproject.toml` 同时注册 `vllm.general_plugins` 和 `vllm_omni.general_plugins` 入口点 `sophon_realtime:register`。`register()` 幂等：注册根 config（`model_type: sophon_realtime`）、talker 模型类、`PipelineConfig`；Thinker 模型类来自另一个包 `duplexjev-vllm`（PyPI 公开，Apache-2.0，约 800 行，复用 vLLM 自带的 Ultravox）。 |
| 模型目录 | 根 `config.json` 只描述布局；`thinker/`、`talker/`、`voices/` 各是一个阶段的权重。`StagePipelineConfig.model_subdir` 让每个阶段读自己的子目录。 |
| 阶段 | 三个：0 thinker（`LLM_AR`，文本 + latent 输出）→ 1 tag-tts talker（CosyVoice3 LM，`LLM_AR`，语音 token）→ 2 flow + HiFT 声码器（`LLM_GENERATION`，TensorRT，多会话的块合批）。 |
| 连接器 | `SharedMemoryConnector`，`async_chunk: true`：thinker 每写一步就把**累计**文本重新分词后发给 talker（`proc.thinker2talker_async_chunk`，留最后一个 token 等合并）；talker 的语音 token 按 10、10、20、40 的块、带 50 个 token 左上下文发给 flow。 |
| 双工 | `session_mode: duplex` + `duplex_session.max_sessions: 32`，插件类 `SophonRealtimeDuplexPlugin(DuplexModelPlugin)`：自己的 `PcmAppendBuffer` 吞下麦克风音频，只在需要回复时才吐出一次 append；轮次判定、投机回复、打断、历史截断全在插件里（见第 1 节第 2 条）。 |
| 部署 | `install.sh`：uv 建 Python 3.12 venv，`vllm==0.30.0`、`vllm-omni==0.30.0`、`duplexjev-vllm==0.4.0`、TensorRT、插件 `-e`，下载权重。`start.sh`：开 CUDA MPS 让三个阶段进程并发用卡，`sed` 出部署 yaml，`vllm serve … --omni`，等 `/health`，再等后台预热。每个阶段一个 `gpu_memory_utilization`（0.62 / 0.08 / 0.08）。 |
| 数字 | 32B Tag，H100：首包 1 路 0.67 s，16 路 0.75 / 1.07 s，约 65 GB；没有 TensorRT 时 16 路首包约 2.4 s。Flash（单次前向的语音阶段）1 路 0.31 s。 |

## 3. 我们的部件放到哪里

| 部件 | 现在 | vLLM-Omni 里 |
| --- | --- | --- |
| Nemotron 流式编码器（0.6B，cache-aware，160 ms 一块两帧） | 引擎线程里 `BatchedEncoder`，每会话一行缓存 | **Stage 0 里面**，和 NemotronVoiceChat 的 perception 一样：每个请求一个 `LiveUserEncoder`（第一阶段），之后在 `preprocess_batch` 里按行合批。备选：放在插件（API 进程）里算好帧再随 append 下发（见第 6 节）。 |
| `audio_proj`、`UserChannelFusion`（38 帧窗口）、控制嵌入 | `BatchedThinker._step_body` | Stage 0 模型类的 `preprocess`：算出每个位置的嵌入当 `inputs_embeds` 交给 vLLM；融合窗口 `zhist` 是模型自己的逐请求状态。 |
| MiMo 32 层 + norm + `lm_head` | 手写 bmm 注意力 + 融合 delta 规则 + CUDA graph | **vLLM 原生 `Qwen3_5ForCausalLM`**（分页 KV、mamba 状态、continuous batching、CUDA graph）。 |
| pad 偏置、次优 token、pad 余量、yield 概率（`control_head` + V4 音频 yield 头） | 同一个 graph 里 | `compute_logits` 加 pad 偏置；`postprocess` 读本步隐状态算其余几个，作为多模态输出交给插件。 |
| 会话状态机（`BatchedSession`：开 / 关槽位、yield、回复头、工具调用、强制回复、native listening） | 引擎线程 | 第一阶段：最小子集 `FrameFeedback` 在 Stage 0 内（原因见第 5 节）；第二阶段：把 `BatchedSession` 整个搬到 Stage 0 内，不重写。 |
| 系统提示词前缀缓存（快照拷贝） | `Engine._snapshot_for` | 第一阶段关掉前缀缓存，每会话预填充一遍；第二阶段做模型侧快照（第 7 节风险 3）。 |
| dots.tts talker（2B 连续 AR + 流匹配 DiT 头，160 ms patch，bridge 读 Thinker 隐状态） | 进程内线程 / 独立进程，`TalkerPool`、`--batched-dots`、`--batched-dit` | **Stage 1**，`LLM_AR`，非 token 输出：dots 的 LLM 走 vLLM 分页 KV，每步的输入嵌入由模型自己给（文本 token 嵌入 + bridge(h)，或上一 patch 的 latent），`postprocess` 跑 DiT ODE 出 patch latent。先例是 VoxCPM2（MiniCPM4 + 局部 DiT 的连续 latent，`recompute_preemption: fail`）。 |
| AudioVAE 声码器（48 kHz，逐层缓存流式） | `stream_vocoder.py` | **放在 Stage 1 里**（VoxCPM2 也把增量 VAE 放在 AR 阶段里），少一次连接器转发；如果合批收益大再拆成 Stage 2（`LLM_GENERATION`，sophon / PersonaPlex 的 code2wav 形态）。 |
| Thinker → talker | 进程内消息：`start` / `token`+隐状态 / `next_patch` / `yield` / `finished` | `SharedMemoryConnector` + `async_chunk`，每帧一块：文本 token、它的 4096 维隐状态（8 KB）、帧标志。yield 时插件结束该回复在 Stage 1 的请求。 |
| WebSocket 协议（`session.start`、PCM16 二进制、`reply.*`、`yield`、`tool_call`） | `batched_server.py` | vLLM-Omni 给的是 OpenAI Realtime 风格的 `/v1/realtime`（base64 `pcm_f32le`）。现有客户端和网关不能直接连，需要一层适配（第 8 节问题 1）。 |

## 4. vLLM / vLLM-Omni 已有的 vs 我们要写的

已有：Qwen3.5 混合骨干（含 fp32 gated-delta 状态，`mamba_ssm_cache_dtype: float32`）；多阶段流水线、阶段间共享内存
连接器、`async_chunk` 流式转发；duplex 会话框架（会话、租约、可续请求、append 计费与回滚、`/v1/realtime`）；
80 ms 精确分块的 PCM 缓冲（NemotronVoiceChat 的 `NemotronVoiceChatPcmAppendBuffer`，与模型无关，直接复用）。

要写（括号里是本次已有的骨架）：

1. 插件包与注册（`amphionlive_vllm/__init__.py`、`pyproject.toml`）。
2. 模型目录打包：不拷权重，软链接 MiMo，写 `thinker/config.json`（MiMo 原 config，`architectures` 改为
   `AmphionLiveThinker`，加 `amphionlive` 段：检查点、编码器、融合 / 帧设置、LoRA 设置）（`package.py`）。
3. 权重加载：`lm.pt` 整体替换，或者把 `lora.pt` 在 **HF 名字空间里、融合之前**逐张合并到基座（MiMo 发布版或
   Stage-3 的 `lm.pt`，规则直接调用 `amphionlive1.model.thinker_lora_base`），再交给 vLLM；头部权重
   （`audio_proj.pt`、`heads.pt`）按名字分到包装类的子模块（`weights.py`）。单元测试在一个小随机 Qwen3.5 上证明：
   流式合并的结果与现在服务端的 `merge_lora` 逐比特一致（fp32 和 bf16），发布版名字（`model.language_model.*`、视觉塔、
   MTP）规整后与 `Qwen3_5ForCausalLM.state_dict()` 一一对应，每个张量都落到 vLLM 的某个参数上。
4. Thinker 模型类：包 vLLM 的 `Qwen3_5ForCausalLM`，`preprocess` 出融合嵌入，`compute_logits` 加 pad 偏置，
   `postprocess` 出 yield 概率等，`load_weights` 走第 3 条；融合、yield 头、编码器**直接复用** `amphionlive1` 的模块
   （`thinker.py`，只能在 GPU 节点上跑，CPU 上只检查语法）。
5. 槽位协议：插件和 Stage 0 之间每个位置的输入（token、yield、是否读用户帧、closed、pad 偏置），append 的
   `model_fields` 编解码；`FrameFeedback`（`frame_input` / `frame_output` 的听写部分，同样的规则和顺序，yield 判定直接调用
   `deferred_listening.advance_yield`）；`EncoderClock`（编码器什么时候有几帧，`LiveUserEncoder.push` 的规则）
   （`slots.py`、`append_plan.py`）。
6. duplex 插件：能力声明、采样参数、`plan_append`、输出投影（`duplex.py`，投影成现有协议事件的 data plane 还没写）。
7. 部署 yaml：按显存预算算每阶段份额，生成两份（只 Thinker / 带 talker）（`deploy.py`、`deploy/*.yaml`）。
8. 第二阶段：dots talker 模型类与声码器、连接器处理函数、`BatchedSession` 迁入、工具调用、插入、问候语、录音、
   协议适配、安装和启动脚本。

## 5. 逐帧循环怎么放进 vLLM

vLLM 以请求和 token 为中心；我们是「每 80 ms 一步，输入是上一步输出和这一帧用户音频的融合」。可续请求解决了大部分：

- 会话 = Stage 0 上的一个请求；第 1 次 append = 系统提示词 + 第一帧，之后每次 append = 一帧（之前插入的文字在它前面
  预填充，和现在引擎「插入在该会话下一帧之前预填充」一致）。`max_tokens: 1`、`ignore_eos: true`、`temperature: 0`。
- 每次 append 调度的位置的 `prompt_token_ids` 只是占位（调度器记账用），真正的嵌入在 `preprocess` 里由模型状态算出。
  所以 `recompute_preemption: fail`（被抢占后无法从 token 重算），前缀缓存关掉。

剩下两个我们特有的问题：

**下一帧的输入取决于上一帧的输出。** 帧 f+1 的音频到达、插件规划 append 的时候，帧 f 的结果未必已经回到插件。所以输入
规则（pad / `<|im_start|>` / yield 被消费）不能放在插件里，要放在 Stage 0 里，和 NemotronVoiceChat 把「上一个文本 token」
留在 worker 侧同一个做法：live 帧槽位标 `auto`，由 Stage 0 的 `FrameFeedback` 填。插件只负责事件、工具、配置。

**编码器两帧一出。** `att_context_size [56, 1]` 下编码器每 160 ms 出两帧（帧 k 为奇数时在补齐后的第 1280k+256 个样本到达时
就绪）。一次 append 只采样一次，所以一对帧里的第二帧要等下一次 append（下一块 80 ms 音频）才能跑：一半的帧多等 80 ms，
平均约 +40 ms 反应延迟。现在的引擎是两帧连着跑。要消掉它，需要一次 append 调度两个位置、第二个位置用第一个的采样结果
（vLLM 正常 decode 就是这样，`max_tokens: 2`，第二个位置由 `FrameFeedback` 在 worker 内构造）——框架是否允许按 append
设 `max_tokens`，第一次上卡时确认（问题 3）。`append_plan.py` 已断言「每次 append 至少有一帧可读」（第 n 块音频后已有
≥ n 帧）并给出每帧的等待时间。

## 6. 编码器放哪

默认放 Stage 0 内（NemotronVoiceChat 的做法，合批在 worker 内完成，帧不过进程边界）。插件用 `EncoderClock` 纯计算
知道哪次 append 有帧可读，不用跑编码器；第一次上卡要用真实 `LiveUserEncoder.push` 的返回值校准它。

备选：编码器放在插件（API 进程）的一个线程里，append 直接带 1024 维帧（每帧 4 KB）。好处是帧就绪时刻精确、Stage 0
只剩纯 LM；坏处是 API 进程要占 GPU 跑 NeMo、和 asyncio 循环抢 CPU。`SlotBatch` 两种都支持（`pcm` 或 `user_frames`），
后者也是逐帧对拍（teacher forcing）用的入口。

另一个可选：vLLM-Omni 自带 vendored NeMo FastConformer（`nemotron_voicechat/nemo_vendored/`），如果能加载我们的 `.nemo`，
就不用在 vLLM 环境里再装 NeMo（现在 NeMo 要 `--no-deps` 才能和 transformers 5 共存）。

## 7. 风险

1. **每帧的框架开销与并发。** 16 路就是每秒 200 次 append，每次经过 API 进程 → 引擎核心 → worker → 输出处理 → 插件。
   现有 duplex 先例只验证到 1 路（thinker ≤ 4 路）。如果单步开销把 16 路的 p99 推过 80 ms，结论就是「vLLM-Omni 只做
   部署外壳，Thinker 仍用自研引擎」。第一次上卡最先测这一条（第 9 节第 4 步）。
2. **逐请求的 Python 开销。** vLLM 只给骨干捕获 CUDA graph；融合窗口、两层 window transformer、yield 头、编码器在
   `preprocess` / `postprocess` 里按请求跑 eager，16 路 × 每帧几个毫秒会吃掉预算。需要 `preprocess_batch` 合批（第二阶段），
   最好再捕获成 graph。
3. **模型自有状态与 vLLM 的缓存机制。** 前缀缓存会跳过 `preprocess`，融合窗口就缺了；抢占重算无法恢复。所以都关掉。
   代价是每个新会话都要预填充完整系统提示词（现在是一次 100–200 MiB 的快照拷贝）。第二阶段：vLLM 的混合模型前缀缓存 +
   按提示词哈希保存 `zhist`。
4. **数值。** vLLM 的 gated-delta（FLA 分块核）和注意力核与我们的 bmm 写法不同，打平处的 token 会不同——批大小不同时现在
   就有这种差异（`batched-engine.md` 第 4 节）。验收按行为（回复帧、文本、yield 时刻）而不是逐 token；gated-delta 状态必须
   fp32。还要确认 MRoPE（`mrope_section [11, 11, 10]`）在 1 维位置下退化成我们的 RoPE。
5. **pad 偏置的行序。** `compute_logits` 只拿到要采样的行，骨架假设它们按 `preprocess` 调用顺序排列；不成立就改用
   vLLM-Omni 的 MRv2 自定义采样器（NemotronVoiceChat 用的 `mrv2_custom_sampler`）。
6. **重入。** 运行时若对同一位置重复调用 `preprocess`（重试），`FrameFeedback` 和编码器状态会被推进两次；要按
   `al_seq` 和位置做幂等（NemotronVoiceChat 有同样处理）。
7. **talker 才是瓶颈。** 同卡一个 talker 线程只能实时 4–5 路同时说话（`batched-engine.md` 6.2）。把 dots 搬进 vLLM 只解决
   LLM 部分的批处理；DiT ODE 和声码器仍要自己合批（已有 `--batched-dit` 实现，未上线）。sophon 靠 TensorRT 和 MPS。
8. **环境。** vLLM-Omni 0.34 要求 `transformers>=5.16.1,<5.23`（我们是 5.14.1），torch 版本跟 vLLM 走；NeMo 仍需
   `--no-deps`；建议独立 venv，不动现有 `.env`。
9. **框架变化快。** 0.30 → 0.34 之间 PersonaPlex 的 duplex 适配模块已经改名重构，`PipelineConfig` 也加了字段。版本钉死，
   升级当作一次单独的移植。
10. **未覆盖的检查点形态。** 融合版（V4.x / V5，含 `open_user_norm`、V4 音频 yield 头）已覆盖；无融合的交错布局
    （`interleave_config`，`amphionlive1/interleave.py`）骨架直接报 `NotImplementedError`。
11. **协议。** 客户端（LiveCode、手机网页、网关的 `/status` 解析）说的是我们自己的 WebSocket 协议，不是 OpenAI Realtime。

## 8. 待定问题

1. 协议适配放在哪：网关里转（网关不在本仓库），还是 vLLM-Omni 进程旁边一层薄代理，还是给 vLLM-Omni 加一个自定义 endpoint？
2. 目标版本：建议 `vllm==0.34.0` + `vllm-omni==0.34.0`（发布于 2026-11-16）。sophon 用 0.30.0；0.30 也有 NemotronVoiceChat
   和可续请求，但 0.34 已经只剩 Model Runner V2。
3. 框架是否允许按 append 设 `max_tokens`（消掉一对帧里第二帧的 80 ms 等待），以及插件规划 append 时帧 f 的输出是否必然已到。
4. 首个目标检查点是哪一个（V4.2 融合版？还是之后的交错版？），决定第一阶段要不要先做 `interleave`。
5. GPU：需要一张**非生产**的卡（第 9 节）。现在生产 H20 只剩约 9 GB 空闲，而且 11-26 起生产机只读，不能用。
6. talker 用一个阶段（含声码器）还是两个；dots 的 LLM 是否能直接用 vLLM 已注册的架构（需看 dots.tts 源码，第二阶段）。

## 9. GPU 测试计划（第一次上卡）

前提：一张空闲的 80 GB 卡（H100 / H800 / A100 80G，或一台非生产的 H20）。只 Thinker 的配置按预算约 34 GiB
（16 路 × 16384 槽：权重 18、编码器 2.5、头 0.3、KV 8.0、gated-delta 0.8、开销 4），48 GB 卡也能跑；带 talker 再加约
13 GiB（约 47 GiB）。磁盘约 60 GB（三份基座约 28 GB、检查点、两个 venv）。

| 步骤 | 内容 | 通过标准 | 预计 |
| --- | --- | --- | --- |
| 0 | 新 venv（Python 3.13）：版本按 `model_serving/vllm_omni/env/constraints-vllm-omni-0.34.txt`（`vllm==0.34.0`、`vllm-omni==0.34.0`、torch 2.14.0 / CUDA 13.0、transformers 5.22.2），`pip install -e model_serving/vllm_omni`，NeMo 3.0.0 `--no-deps`；再跑 `env/pin_cuda_compiler.sh <venv>` 把 nvcc 钉到 13.0（见下）；跑 `tests/`。 | 导入成功，CPU 测试全过，`pin_cuda_compiler.sh` 的版本检查通过 | 1–2 h（含下载） |
| 1 | `python -m amphionlive_vllm.package …`（运行设置的开关和线上 `batched_server` 启动参数一致，现在是 `--speech-delay-frames 0`；`header_frames` 等按同样的规则从 `train_config.yaml` 读），`vllm serve <dir> --omni --deploy-config amphionlive_vllm/deploy/amphionlive1_thinker_1gpu.yaml`（先 `--max-sessions 1`）。 | 加载完成；日志里 LoRA 合并数与现服务端一致；无 missing / unexpected 权重；显存与预算差 < 15% | 1 h |
| 2 | 对拍：(a) `EncoderClock` 与 `LiveUserEncoder.push` 的帧数逐块一致；(b) 同一系统提示词预填充后最后一个位置的隐状态与 `BatchedThinker.prefill` 比较；(c) 在同一张测试卡上用现有 `batched_server`（`--record-dir`）跑一遍 `config/smoke-question.wav`，得到参考 trace（`frames.jsonl` 有每帧 closed / consumed / p_yield / pad_margin，但 token 存的是解码文本；参考 trace 需要另存 token id 和编码器帧），再以 `frame_slot` + `user_frames` 逐帧强制回放到 vLLM。 | (b) 余弦 > 0.999；(c) 在第一个打平点之前 token 逐帧相同，yield 概率差 < 0.01，qa 和 delegation 都在第 46 帧开始回复 | 2–3 h |
| 3 | 实时单路：live 帧（`auto` 槽位 + PCM）跑 `/v1/realtime`，同一录音。 | 回复帧、文本与生产单会话相同或只差打平 | 1–2 h |
| 4 | 并发 1 / 8 / 16 路（录音回放加静音，30% 打断），每档 5 分钟。测：引擎每步耗时 p50 / p99、append 到输出的延迟 p50 / p99、每帧额外等待（一对帧的第二帧）、每路 CPU、显存。 | 对照现状：`frame_ms` p50 20.7（1 路）/ 14.1（8 路）ms，16 路最大 21.7 ms；输入延迟 16 路 p50 / p99 67 / 102 ms。**16 路 p99 ≤ 80 ms 才值得继续**，否则走第 7 节风险 1 的结论 | 2–3 h |
| 5（第二阶段） | 带 talker：首包（现状单路 521 ms，8 路 p50 2497 ms）、audio RTF（现状 8 路 0.826）、同时说话路数上限。 | 首包单路 ≤ 0.6 s，8 路不差于现状 | — |

第一次上卡总计约一个工作日（6–8 h）。

**环境里的 CUDA 编译器（11-28 上卡后补充）。** FlashInfer 的采样核在第一次用时用 venv 里的 nvcc 现场编译。torch 2.14.0
依赖 `cuda-toolkit==13.0.3`（运行时 13.0.96），但 nvcc 不在它的默认依赖里，单独装时解析到最新的 13.5.37，编译时报
`CUDA compiler and CUDA toolkit headers are incompatible`，11-28 只好用 `VLLM_USE_FLASHINFER_SAMPLER=0` 绕开。修法是装
同一工具包的编译器：`pip install "cuda-toolkit[nvcc,crt,nvvm]==13.0.3"`，即 `nvidia-cuda-nvcc==13.0.88`、
`nvidia-cuda-crt==13.0.88`、`nvidia-nvvm==13.0.88`（腾讯镜像上 py3.13 / x86_64 都有，2026-11-28 用 `pip index versions`
查过；13.0.x 里 88 是最新）。`env/pin_cuda_compiler.sh <venv>` 做这一步并检查版本一致；改完要清一次 FlashInfer 的 JIT 缓存。
不要装 `flashinfer-python[ptx]`，这个 extra 要求 nvcc ≥ 13.2。其余两个启动环境变量照旧：`OMEGACONF_MAX_YAML_EXPANDED_NODES=1000000`
（NeMo 读 `.nemo` 配置）、`HF_HUB_OFFLINE=1`。

**CUDA graph（11-28 没有捕获，原因与修法）。** 11-28 的 `serve.log` 里是三步：(1) 两层
`set_current_vllm_config(check_compile=True)` 都报「`torch.compile` is turned on, but the model … does not support it」，
即 `Qwen3_5Model` 的 `@support_torch_compile` 没有生效（`do_not_compile`），没有可编译子模块；(2) 于是
`FULL_AND_PIECEWISE` 被降成 `FULL_DECODE_ONLY`（`compilation.py`：「neither a compiled submodule nor breakable CUDA graphs」）；
(3) vLLM-Omni 的 `OmniGPUModelRunner` 对「有多模态输出、却没声明 forward 返回张量」的模型去掉全部 FULL 图
（`_needs_capture_tensor_unwrap`），最后什么都不剩：「Skipping encoder and decoder CUDA graph capture」，骨干全程 eager。
修法：`AmphionLiveThinker` 的 forward 本来就只返回骨干隐状态张量、多模态输出在 `postprocess` 里算，按 0.34 的约定声明
`mrv2_forward_returns_tensor = True`（BreezeTTS、Qwen3-Omni talker 同样写法）。这样每帧一行的 decode 步走 FULL 图，
`preprocess` 的嵌入由 runner 拷进静态缓冲区。第 (1) 步为什么没编译，日志里看不出：下次上卡看
`AmphionLive thinker compile: …` 这行（插件日志改挂在 `vllm.` 下面，之前 worker 里的插件日志全被吞了）；若仍然没有编译子模块、
又需要 prefill 也走图，再试 `compilation_config.use_breakable_cudagraph`。第 4 步之前出现的问题（MRoPE、行序、重入）都在 `thinker.py` 标了 `TODO(gpu)`。

## 10. 工作量估计（人日）

| 步骤 | 内容 | 估计 |
| --- | --- | --- |
| 1 | 环境、打包、Thinker 加载与权重对拍（第 9 节 0–2） | 2–3 |
| 2 | 逐帧强制回放对拍到行为一致，修数值与 RoPE / 行序问题 | 3–5 |
| 3 | 实时 duplex 的 Thinker：`BatchedSession` 迁入 Stage 0（回复头、工具调用、强制回复、native listening）、插入、data plane 事件 | 5–8 |
| 4 | 多会话性能：`preprocess_batch` 合批融合与编码器、graph、16 路压测 | 4–6 |
| 5 | dots talker 阶段（LLM on vLLM + DiT 头 + bridge + 流式声码器 + yield 中止） | 10–15 |
| 6 | 一条命令：`install.sh` / `start.sh`、预热、`/healthz` 与 `/status`、协议适配 | 3–5 |
| 7 | 长时间压测、与 `batched_server` A/B、发布文档 | 3–5 |
| | 合计 | **30–47** |

第 4 步的结果决定后面是否继续：如果 16 路过不了，第 5–7 步改成「只把 talker 搬进 vLLM-Omni，Thinker 留在自研引擎」，
或者暂停移植。

## 11. 代码地图

| 文件 | 内容 | 能否在 CPU 上测 |
| --- | --- | --- |
| `model_serving/vllm_omni/pyproject.toml` | 包 `amphionlive-vllm`，两个入口点 | — |
| `amphionlive_vllm/__init__.py` | `register()`：没有 vLLM 时只注册根 config 后返回 | 是 |
| `amphionlive_vllm/weights.py` | 名字规整、LoRA 流式合并、检查点选择、头部权重路由 | 是 |
| `amphionlive_vllm/package.py` | 打包服务用模型目录（软链接，不拷权重） | 是 |
| `amphionlive_vllm/deploy.py`、`deploy/*.yaml` | 显存预算与部署 yaml 生成（检查与入库文件一致） | 是 |
| `amphionlive_vllm/slots.py` | 槽位协议、`FrameFeedback`、`EncoderClock` | 是 |
| `amphionlive_vllm/append_plan.py` | 每次 append 调度哪些槽位 | 是 |
| `amphionlive_vllm/thinker.py` | Stage 0 模型类 | 只检查语法 |
| `amphionlive_vllm/duplex.py` | duplex 插件 | 只检查语法 |
| `amphionlive_vllm/pipeline.py` | `PipelineConfig`（第一阶段只有 Stage 0） | 只检查语法 |

运行测试（不需要 GPU，需要 torch、pyyaml、pytest；transformers ≥ 5 时多跑小模型的权重测试）：

```bash
cd model_serving/vllm_omni && python -m pytest -q tests
python -m amphionlive_vllm.deploy        # 改了 DeployParams 后重新生成 deploy/*.yaml
```
