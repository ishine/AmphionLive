# vLLM-Omni 下一步：Thinker 继续移植，还是只搬 talker

- 写于 2026-11-29 08:37（北京时间），依据是 11-28 的 H20 验证（`VERIFY-20261128.md` A 节）和本分支 `feat/vllm-omni`
  到 `2e747d1` 为止的代码。本文没有新的 GPU 数据，下面的「估计」都标明了依据和假设。
- 框架版本统一用 vLLM 0.34.0 + vLLM-Omni 0.34.0（环境见 `env/constraints-vllm-omni-0.34.txt`），不为旧版本写兼容层。

## 一、先说结论（不需要背景也能看懂）

**建议走方案二：只把说话的部分（dots.tts talker）搬到 vLLM-Omni，听和想的部分（Thinker）留在现在的自研引擎里。**
动手之前先花 2–3 天在一张非生产卡上做一次摸底测试，数字达标再投入完整开发。

理由，用大白话说：

1. **Thinker 搬过去以后变慢了，而且慢在我们自己的部分。** 现在线上引擎 16 路同时在线，每一步十几毫秒到二十毫秒出头。
   搬到 vLLM-Omni 以后，1 路还行，4 路起就跟不上实时，16 路每一步要 357 毫秒，是 80 毫秒预算的 4 倍多。
   每多一路大约多 15–20 毫秒，基本都花在「每一路单独跑一遍听音频的编码器和融合层」上，骨干网络本身只占 12 毫秒左右。
2. **把这部分改成多路一起算，估计也只能勉强擦线，没有余量。** 改完后 16 路的每帧延迟 p99 估计在 80–110 毫秒之间，
   门槛是 80 毫秒。就算过了，Thinker 搬过去也不会比现在快，还要再补回复头、工具调用、强制回复、打断回放等一整套逻辑，
   其中「回复头和第一个字在同一帧里写完」这一条，vLLM-Omni 现在「每次只采一个 token」的接口可能根本做不到。
3. **真正卡住容量的是 talker。** 现在同一张卡上大约只能 4–5 路同时说话，再多所有人的声音都会变慢；
   8 路同时说话时首包要 2.5 秒左右。talker 里那个 2B 的语言模型，正是 vLLM 最擅长的东西（多路合批、显存分页、CUDA graph）。
   搬过去的目标是同一张卡上同时说话的路数翻倍（8 路以上），8 路首包降到 1 秒以内。
4. **方案二的风险主要在「两个进程抢一张卡」。** 10-22 的压测已经吃过这个亏：talker 放在另一个进程里，Thinker 只分到
   三分之一的 GPU，16 路全部积压。所以摸底测试最重要的一项，就是在同一张卡上同时跑 16 路 Thinker 和 N 路说话，
   看 Thinker 还能不能保持实时。

**需要李珈祺决定的事**（详见第六节）：选哪个方案；talker 允许和现在差多少（vLLM 的算子不会逐比特一致）；
目标检查点和 talker 版本；能不能给一张非生产卡用 2–3 天；部署卡上能不能开 CUDA MPS。

## 二、11-28 测到了什么

| 项目 | 结果 |
| --- | --- |
| 1 路 | 每帧（append 到输出）p50 41 ms，p99 74 ms，99% 的帧按时处理 |
| 4 / 8 / 16 路 | 只处理了 81% / 47% / 24% 的帧；推算每步约 110 / 191 / 357 ms |
| 每多一路 | 每步多约 15–21 ms（4→16 路按 110→357 ms 拟合约 20.6 ms，截距约 28 ms），线性增长 |
| 只测骨干（同卡，vLLM） | 16 路、8192 上下文每步 p50 11.7 ms、p99 12.0 ms |
| 线上自研引擎 | `frame_ms` p50 12.3、p99 14.4 ms；10-22 压测 16 路批处理步最大 21.7 ms，只听 64 路达标 |
| 文字对拍 | 5 句里 4 句逐字相同；多一句开场白、少一句重复 |
| GPU 利用率 | 27–32%（每路的小算子和同步把 GPU 饿着） |

这次之后在本分支修掉的问题（都只在本地，没有推送，没有上卡验证）：

| 提交 | 内容 |
| --- | --- |
| `c8d3af4` | 回复头 `assistant\n<think></think>` 不再进文字：按线上 `BatchedSession` 的规则读 token 流（`reply_framing.py`），文字按整段解码、半个汉字不发 |
| `33cd168` | 插件声明 80 ms 的静音单元（`silence_continuation_samples = 1280`）；只 Thinker 的部署不再做「等音频」的启动预热（否则每次启动都卡住客户端最多 150 s） |
| `fc90344` | venv 里的 nvcc 钉到 13.0（`cuda-toolkit[nvcc,crt,nvvm]==13.0.3`），FlashInfer 采样核可以编译 |
| `e009a52` | 打包时的运行设置按 `batched_server` 的规则取（`--speech-delay-frames 0` 与线上一致） |
| `2e747d1` | 声明 forward 返回张量（`mrv2_forward_returns_tensor`），让 vLLM-Omni 捕获 FULL CUDA graph；插件日志能在 worker 里看到了 |

还要说明两点：

- 11-28 报告里「起始帧晚 1–2 帧来自 `speech_delay_frames`」的判断不对：第一阶段 Thinker 根本不读这个设置，它只影响
  talker 第一个 patch 的时间。晚的那几帧来自回复头：线上（checkpoint-6000，`header_frames: 0`）在 `<|im_start|>` 那一帧里
  就把回复头和第一个字写完，vLLM 这边模型一帧写一个头 token，第一个字要晚 4–5 帧（约 0.3–0.4 s）。
- 这次 16 路是在 eager（没有 CUDA graph）、关掉 FlashInfer 采样的情况下测的。上面的 FULL graph 修复只影响骨干那 12 ms
  左右，不改变「每路 15–20 ms」的结论。

## 三、方案一：在 vLLM-Omni 里把编码器和融合层跨会话合批（修 Thinker 的扩展性）

### 要做什么

`AmphionLiveThinker.preprocess` / `postprocess` 现在按请求逐个跑：每路自己的 `LiveUserEncoder`、`audio_proj`、
`UserChannelFusion`（38 帧窗口）、yield 头，`postprocess` 里还对每路再算一次 `lm_head`（4096 × 15 万词表），并且有好几次
`.item()` / `float()` 这样的 GPU 同步。要改成：

1. 帧步合批（vLLM-Omni 0.34 的 `preprocess_decode_batch_mrv2` 钩子，每请求一个位置的 decode 行一次全给）：一步里所有会话的
   编码器块合成一个批（复用线上的 `live_encoder.BatchedEncoder`），`audio_proj`、融合窗口按行合批（复用
   `BatchedThinker._step_body` 的写法），每路的 `zhist` 放进一个按行索引的大张量；系统提示词那种多位置的 append 仍走逐请求
   `preprocess`（或 `preprocess_batch_mrv2`，它只管 prefill 行）；
2. `postprocess_batch_mrv2` 合批：一次 `lm_head` 出所有行的 runner-up、pad 余量，yield 头一次算完，整步只同步一次；
3. 可能的话把 pre / post 也捕获成 CUDA graph（vLLM 只管骨干的 graph，这部分要自己做，NemotronVoiceChat 也没做到）。

### 能不能过 16 路（估计）

| 部分 | 现在（16 路） | 合批后（估计） | 依据 |
| --- | --- | --- | --- |
| 骨干 | eager，约 15–25 ms | FULL graph 约 12 ms | 11-28 只测骨干 11.7 ms |
| 编码器 + 融合 + 头 | 16 × 约 15–20 ms | 约 8–12 ms | 线上 `BatchedEncoder` 单独约 7 ms；融合和头合批后各 1–2 ms |
| 调度与 CPU（同步调度，不能重叠） | — | 约 3–5 ms | vLLM v1 16 请求的经验值，未实测 |
| **每步合计** | **约 357 ms** | **约 23–30 ms** | |

每帧延迟还要加上框架链路（API 进程 → 引擎核心 → worker → 输出处理 → 插件 → WebSocket）。1 路时 p50 41 / p99 74 ms，
扣掉 1 路的单步时间（估计 20–25 ms），链路本身 p50 约 16–20 ms、p99 约 50 ms。16 路时一帧到达时可能正好赶上上一步在跑，
最坏要等一整步，所以：

- p50 ≈ 链路 18 + 半步等待 13 + 一步 27 ≈ **55–65 ms**；
- p99 ≈ 链路 50 + 一步等待 27 + 一步 27 ≈ **85–110 ms**。

**结论：大概率仍过不了「16 路 p99 ≤ 80 ms」，最好情况擦线，没有余量。** 这个估计里最不确定的是链路的尾延迟
（200 次 append/s 在 Python asyncio 里的表现），只有上卡才知道。

此外即使过了，还有这些硬骨头（不做就不能替换线上）：

- 回复头与第一个字同帧写完（`header_frames: 0`）、工具调用、强制回复、打断回放：都要在一次 append 里采样多次。
  vLLM-Omni 0.34 的可续请求是一次 append 采一个 token（`max_tokens: 1`），能不能按 append 改，还没确认（设计文档第 8 节问题 3）。
  做不到的话，回复会比线上晚 4–5 帧、工具调用会拖住帧循环。
- 一对编码器帧里的第二帧要多等 80 ms（平均 +40 ms 反应延迟），同样是「一次 append 只采一次」造成的。
- 系统提示词前缀快照（现在每路新会话要重新预填充整段提示词）。

### 工作量

| 内容 | 人日 |
| --- | --- |
| 编码器 / 融合 / 头合批，去掉逐路同步 | 4–6 |
| pre / post 的 graph（可选） | 1–2 |
| 上卡复测 1 / 4 / 8 / 16 路 | 1 |
| **只为回答「能不能过 16 路」** | **6–9** |
| 过了以后：`BatchedSession` 迁入、多次采样、工具与插入、前缀快照 | 10–16 |
| talker 无论如何都要做（见方案二） | 10–15 |
| **方案一走到能替换线上** | **约 26–40** |

## 四、方案二：只把 dots.tts talker 搬到 vLLM-Omni，Thinker 留在 `batched_server`

### 要做什么

- **talker 阶段**（vLLM-Omni 0.34，一个 `LLM_AR` 阶段，先例是 VoxCPM2）：
  - dots 的 2B 自回归语言模型走 vLLM 的分页 KV、连续批处理和 CUDA graph；每步的输入嵌入由模型类自己给
    （文本 token 嵌入 + bridge(Thinker 隐状态)，或上一个 patch 的 latent）；
  - `postprocess` 跑流匹配 DiT 头：每个 160 ms patch 10 步（NFE）、CFG 2 倍，所有说话的会话合成一批（复用现有
    `--batched-dit` 的实现）；
  - 流式 AudioVAE 声码器放在同一阶段里（逐层缓存，48 kHz），也按行合批。
- **和 `batched_server` 的接口**：现在 Thinker 给 talker 发的就是一串消息（`start`、`token` + 4096 维隐状态、`next_patch`、
  `yield`、`finished`），`TalkerPool` 是唯一的使用方。新写一个后端实现同样的消息接口，把它们发给 vLLM-Omni：
  - 首选：vLLM-Omni 的 duplex 可续请求，一路会话一个请求，每个 Thinker 帧一次 append（token + 8 KB 隐状态），
    音频从 data plane 以 `response.output_audio.delta` 回来；
  - 备选：如果 0.34 的 append 只收音频负载，就在一个旁路进程里直接用 `AsyncOmni` 引擎，自己定一个本机 socket 协议。
  - 打断：`yield` 时结束这路在 talker 上的请求，已经发出去的音频由网关丢弃（和现在一样）。
- 两边各用各的 venv（`batched_server` 现在是 torch 2.10 / CUDA 12.8，vLLM-Omni 是 torch 2.14 / CUDA 13.0），各自进程，
  不互相导入，不写兼容层。

### 预期收益（估计）

| 指标 | 现在 | 目标 | 依据 |
| --- | --- | --- | --- |
| 同卡同时说话路数 | 约 4–5 路（10-22 实测，单 talker 线程） | **≥ 8 路**，争取 10–12 | dots 的 2B LM 合批后每步几毫秒（H20 显存带宽约 4 TB/s，读一遍 4 GB 权重约 1 ms）；上限由 DiT 算力决定：现有批处理 DiT 单独占卡实测 14 路实时，同卡还要分给 Thinker 约 25% |
| 首包（8 路） | p50 约 2.5 s（11-16 基线：dots LM 每 4 路串行一批） | **≤ 1.0 s** | 连续批处理去掉「第二批等第一批」 |
| 首包（1 路） | 521 ms | 不差于现在（≤ 0.6 s） | 多一次本机 IPC，约 +10–40 ms |
| talker 每块耗时（1 路） | 平均 41–46 ms，最大 103 ms，预算 160 ms | 8 路时 p99 ≤ 160 ms | 11-28 B 项 talker 日志 |

要说清楚的是：这些收益的一部分也能在现有引擎里拿到（`--batched-dots`、`--batched-dit` 已经在 8767 的启动参数里，
11-16 以后线上说话容量没有重新测过）。所以摸底测试第一步是**先在同一张卡上用 8767 的参数重测现在的基线**，
vLLM 的收益要和这个数比，不和 10-22 的旧数比。vLLM 真正多出来的是 dots LM 的连续批处理、分页显存和 graph，
以及以后维护一个标准服务框架而不是一堆自写的调度。

### 风险

1. **两个进程抢一张卡（最大风险）。** 10-22 的 16 路压测：talker 在独立进程里，H20 按时间片平分 GPU，Thinker 只分到
   约三分之一，开始 30 s 输入延迟就到 7 s。后来改成进程内线程 + Thinker 用高优先级 stream 才解决。方案二又回到两个进程，
   需要 CUDA MPS（sophon 就是这么做的）让两边的 kernel 并发，并且要看 MPS 下能不能保证 Thinker 优先。MPS 要在整张卡上
   开守护进程，会影响卡上的其他进程，**生产 H20 上不能试**。
2. **音质等价。** vLLM 的注意力和 GEMM 实现跟现在不同，bf16 下 talker 输出不会逐采样一致；`--batched-dit` 当初就卡在
   「等价性容差没达到」。需要事先定好验收口径（见第六节）。
3. **接口的延迟和稳定性。** 每路每秒 12.5 次 append、每次 8 KB；duplex 框架在 16 路下的尾延迟没测过。talker 有 1 s 的
   提前量（`--talker-run-ahead-ms 1000`），对平均延迟不敏感，但对首包敏感。
4. **dots 的 LM 结构。** 要确认 dots.tts 的 2B LM 能否直接用 vLLM 已注册的架构（看 dots.tts 源码 `b65ca71`）；
   不能的话要自己写一个 vLLM 模型类，工作量上浮 3–5 人日。
5. **两套环境。** 部署时一台机器上两个 venv、两个 CUDA 运行时版本，驱动要支持 13.0（H20 现有驱动已经跑过 0.34，没问题）。

### 工作量

| 内容 | 人日 |
| --- | --- |
| 摸底测试（见第五节） | 2–3 |
| talker 阶段：dots LM on vLLM + DiT 头 + bridge + 流式声码器 + yield 中止 | 10–15 |
| `batched_server` 侧的 vLLM talker 后端（实现 `TalkerPool` 的消息接口） | 3–5 |
| 部署：两个服务的启动 / 停止 / 健康检查、MPS、显存预算 | 2–4 |
| 长时间压测、和现在的 A/B、发布文档 | 3–5 |
| **合计** | **约 20–32** |

本分支能直接复用的：打包（`package.py` 已经链接 `talker/`）、部署 yaml 生成（`full` profile 的显存份额和连接器）、
环境钉版本、插件骨架的写法、CPU 测试的做法。Thinker 阶段的代码留在分支里，不再继续投入。

## 五、下一次要上卡的测试和通过标准

前提：一张**非生产**的 80–96 GB 卡（H100 / H800 / A100 80G，或非生产 H20），2–3 天；不碰 8767 所在的卡。

| 步骤 | 内容 | 通过标准 |
| --- | --- | --- |
| 0 | 用 8767 的启动参数（`--batched-dots --batched-dit --dit-rows N`）在这张卡上测现在的说话容量：1 / 4 / 8 / 12 路同时说话 | 记下基线：首包 p50 / p95、talker 每块耗时 p99、欠载次数 |
| 1 | dots 的 2B LM 单独上 vLLM 0.34：1 / 8 / 16 行 decode 每步耗时（graph） | 16 行每步 ≤ 10 ms |
| 2 | 批处理 DiT（10 NFE、CFG 2）+ 声码器：8 / 12 / 16 行每个 patch 的耗时 | 8 行 ≤ 100 ms、12 行 ≤ 160 ms（160 ms 是一个 patch 的实时预算） |
| 3 | 同卡并发：`batched_server --talker-procs 0` 跑 16 路只听 + 第 1、2 步的 talker 跑 N 路说话，分别在「时间片」和「MPS」下 | Thinker：每帧 ≤ 80 ms、输入延迟 p99 < 200 ms、积压 0；talker：N ≥ 8 时每块 p99 ≤ 160 ms |
| 4 | 端到端原型（只要跑通一条路径）：一路会话从 `batched_server` 经新接口到 vLLM talker | 首包 1 路 ≤ 0.6 s、8 路 ≤ 1.0 s；6 句固定文本两个识别模型的 CER 不差于现在；人耳听 6 对 wav 无新增爆音 |

判定：第 3 步在 MPS 下达标、第 4 步首包达标，就开始完整开发；第 3 步无论如何都保不住 Thinker 实时，就放弃同卡方案，
改为「talker 放第二张卡」或者继续在现有引擎里优化（`--ode-steps`、合批），vLLM-Omni 暂停。

如果李珈祺仍想给 Thinker 一次机会（方案一），对应的测试是：合批版本 1 / 4 / 8 / 16 路各 5 分钟，
**16 路 p99 ≤ 80 ms、100% 的帧按时处理、5 句文字全部和线上一致**，过不了就关掉方案一。

## 六、需要李珈祺决定的事

1. **方案**：同意走方案二并停止 Thinker 移植；或者先花 6–9 人日做方案一的合批再测一次（估计大概率不过）。
2. **talker 的等价口径**：vLLM 下的 talker 输出允许和现在差多少。建议：6 句固定文本 + 3 段真实通话回放，两个识别模型的
   CER 不劣化、说话人相似度下降 ≤ 0.02、人耳盲听不出差别；不要求逐采样一致。DiT 的 NFE（10）和 CFG（2）是否允许改。
3. **目标检查点和 talker 版本**：bridge 读 Thinker 的 4096 维隐状态，接口跟着检查点走。第一版对准哪个检查点
   （v42 / checkpoint-6000 + 现在的 dots.tts？），之后的 talker 改动会不会换 bridge 的输入。
4. **GPU**：一张非生产卡 2–3 天做摸底测试（11-26 起生产 H20 只读，不能用来测）。
5. **部署形态**：上线时能不能在部署卡上开 CUDA MPS（会影响同卡的其他进程，比如现在的 CLAP 服务）；不能的话需要第二张卡给 talker。

## 七、技术附录

### 7.1 11-28 每路成本从哪来（代码位置）

- `thinker.py` `preprocess`：每请求一次 `LiveUserEncoder.push`（`cuda_graph=False`）、一次 `audio_proj`、一次
  `UserChannelFusion`（`history=zhist`），都是 batch=1 的小 kernel。
- `thinker.py` `postprocess`：每请求一次 `language_model.compute_logits(h[None])`（整张词表）、`argmax`、`int()` /
  `float()` 同步三到四次、yield 头一次。
- 合批的接口（vLLM-Omni 0.34 `worker_v2/model_states/omni_model_state.py`）：decode 行走 `preprocess_decode_batch_mrv2`
  （或旧名 `preprocess_decode_batch`），prefill 行走 `preprocess_batch_mrv2`，输出走 `postprocess_batch_mrv2`；
  `run_preprocess` 把每请求的嵌入拷进静态缓冲区，FULL graph 也能用。先例：VoxCPM2、BreezeTTS、Qwen3-TTS talker
  （decode 合批），MiniCPM-o 4.5（prefill 合批）。

### 7.2 CUDA graph

11-28 骨干是 eager：`Qwen3_5Model` 的 `@support_torch_compile` 没生效 → 退成 `FULL_DECODE_ONLY` → Omni runner 因为模型
没声明 forward 返回张量又去掉了 FULL 图。`2e747d1` 声明了 `mrv2_forward_returns_tensor = True`；编译没生效的原因要看下一次的
`AmphionLive thinker compile:` 日志（详见 `docs/models/amphionlive1/vllm-omni-port.md` 第 9 节）。方案二里 talker 阶段要从一开始
就按这个约定写，并确认 dots LM 的编译子模块生效。

### 7.3 方案二的接口草案

| 现在（`talker.py` 消息） | vLLM-Omni talker 请求 |
| --- | --- |
| `('start', rid, f)` | 新建（或复用）该会话的可续请求，记下回复编号 |
| `('token', rid, id, hidden)` | 一次 append：`model_fields` 带 token id 和 bf16 隐状态（8 KB） |
| `('next_patch', rid, f)` | append 的帧号；talker 按 `speech_delay_frames`（线上 0）决定第一个 patch |
| `('yield', rid)` | 结束该请求在 talker 上的当前回复，丢弃未发音频 |
| `('finished', rid)` | 最后一个 append 标 `final`，talker 把剩下的 patch 念完 |

音频回来：每个 patch 一块 48 kHz PCM，按会话 id 路由回 `batched_server`，再走现有的 WebSocket 协议发给网关，
网关和客户端不用改。

### 7.4 版本

vLLM 0.34.0、vLLM-Omni 0.34.0、torch 2.14.0（CUDA 13.0，nvcc 13.0.88）、transformers 5.22.2、flashinfer-python 0.7.3，
Python 3.13。talker 阶段只针对这一组版本写；以后升级当作一次单独的移植。
