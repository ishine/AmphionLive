# AmphionLive

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AmphionLive-yellow)](https://huggingface.co/AmphionLive)

[English](README.md) | [简体中文](README.zh-CN.md)

**面向自然对话与实时交互的全双工语音框架。**

在编程智能体（Pi、Claude Code、Codex CLI 或 DSH）干活的同时和它语音对话，语音模型 AmphionLive-V1 跑在你自己的 GPU 上。

![本机配置一键配置：为 Claude Code 安装插件，确认后显示已配置](docs/assets/one-click-setup.zh-CN.gif)

<sub>本机配置页：一键把语音插件装进宿主。</sub>

AmphionLive 将语音模型、流式音频和可扩展的交互层结合起来，让助手能够边听边说、响应插话，并保持对话连贯。

你可以用它进行语音对话、连接工具与智能体工作流，或构建新的语音应用。它也能无缝集成到你已有的编程智能体中，让你通过语音讨论任务、调整方向和了解进度。

## 快速开始

```bash
git clone https://github.com/AmphionTeam/AmphionLive.git && cd AmphionLive
./scripts/install.sh                      # 安装依赖并构建；加 --dry-run 先看会执行哪些步骤
node harness/hosts/web/serve.mjs --open   # 在浏览器里打开本机配置页
```

在本机配置里一键把插件装进你的宿主，再选择语音模型和音色；各宿主读取同一份设置。之后在宿主里输入 `/live` 就可以说话。只装一个宿主时用 `./scripts/install.sh --host pi|claude|codex|dsh|web`。

国内网络请用 `./scripts/install.sh --mirror cn`，镜像说明见 [mirrors.md](https://github.com/AmphionTeam/AmphionLive/blob/main/docs/get-started/mirrors.md)。

![本机配置：各端插件、模型服务状态和各端共用的语音设置](docs/assets/control-center.zh-CN.png)

本机配置的说明见[浏览器指南](docs/get-started/hosts/web.md#本机配置-set-up-every-host-from-the-page)。想逐步安装，见[源码安装指南](docs/get-started/from-source.md)；简要步骤如下。

### 手动从源码安装

不用 `install.sh` 时，需要 Node.js 22.19+（或 24+）、pnpm 9+ 和 Rust：

```bash
git clone https://github.com/AmphionTeam/AmphionLive.git
cd AmphionLive
pnpm install
pnpm build
pnpm audio:package
```

按对应宿主指南加载插件，然后运行 `/live` 开始语音交互。[源码安装指南](docs/get-started/from-source.md) 包含完整步骤。

使用自部署模型时，先按[模型服务快速开始](model_serving/README.md#quick-start) 启动服务，再配置前端：

```json
{"frontend": {"provider": "amphionlive-1", "websocketUrl": "ws://127.0.0.1:8765", "voice": "serena"}}
```

`amphionlive-1` 用于委派编程任务；`amphionlive-1-qa` 用于普通语音问答。

## 架构

AmphionLive = **Harness（交互框架）** + **Model（模型）**。交互框架运行在你的电脑上：选一个宿主，也就是你要对话的编程智能体，AmphionLive 给它加上语音。模型运行在 GPU 服务器上，也可以用云端 Realtime 接口代替。

```mermaid
flowchart LR
  user(["你：麦克风和扬声器"])

  subgraph local["你的电脑 · 交互框架"]
    direction TB
    hosts["宿主及其编程智能体，选一个<br/>Pi · Claude Code · Codex CLI · DSH"]
    plugin["宿主里的 AmphionLive 插件<br/>core · controller · frontend"]
    audio["音频引擎辅助进程<br/>livecode-voice（Rust）"]
    web["浏览器客户端和本机配置<br/>serve.mjs"]
  end

  subgraph gpu["GPU 服务器 · 模型"]
    model["AmphionLive-V1 服务<br/>前端标识 amphionlive-1"]
  end

  subgraph remote["云服务（可选）"]
    cloud["Realtime 接口<br/>代替 GPU 服务器"]
  end

  user <--> audio
  user <--> web
  audio <-->|"音频帧"| plugin
  plugin <-->|"委派、调整、取消 /<br/>进度、结果、审批"| hosts
  plugin <==>|"全双工 WebSocket<br/>经 SSH 隧道"| model
  plugin <-.->|"WebRTC 或 WebSocket"| cloud
  web <==>|"WebSocket，问答模式"| model
  web -.->|"安装插件，<br/>写入共用配置"| hosts
```

- **插件**加载在宿主里。会话核心判断哪些话要交给编程智能体去做，调整或取消正在做的任务，并告诉语音模型该怎么讲进度。智能体保留自己的模型、工具、权限和插件。
- **音频引擎**是 Rust 辅助进程，负责设备、回声消除和音频流。
- **浏览器客户端**以问答模式直接和 AmphionLive-V1 对话，不带编程智能体；它的本地服务 `serve.mjs` 同时提供本机配置页。
- **AmphionLive-V1** 在一条 WebSocket 上以 80 ms 为一帧同时听和说。

分层和各个包的说明见[架构总览](docs/architecture/overview.md)。

仓库包含两个部分：

- **交互框架**（`harness/`）：可扩展的交互层、音频引擎和宿主集成，包括浏览器客户端与编程智能体插件。会话核心独立于宿主和语音模型；接入的智能体保留自己的模型、工具、权限和插件。
- **模型服务**（`model_serving/`）：在自己的 GPU 上运行 AmphionLive-V1（前端标识为 `amphionlive-1`）全双工语音模型。

训练代码计划发布在本仓库的独立训练分支，目前正在准备中。

### 各部分运行在哪里

| 组件 | 运行位置 | 需要 | 安装方式 |
| --- | --- | --- | --- |
| 宿主及编程智能体（Pi、Claude Code、Codex CLI 或 DSH，选一个） | 你的电脑 | 宿主本身，以及它自己的模型和账号 | [宿主](#宿主) |
| AmphionLive 插件和音频辅助进程 | 你的电脑：Linux x64 或 macOS arm64（Windows 用 WSL 2） | Node.js 22.19+、pnpm；构建辅助进程需要 Rust | `./scripts/install.sh` 加本机配置，或[源码安装指南](docs/get-started/from-source.md) |
| 浏览器客户端和本机配置 | 你的电脑 | Node.js 和浏览器 | [浏览器指南](docs/get-started/hosts/web.md) |
| AmphionLive-V1 服务（`amphionlive-1`） | GPU 服务器 | Linux，一张 40 GB 以上显存的 NVIDIA GPU，驱动支持 CUDA 12.8 | [模型服务快速开始](model_serving/README.md#quick-start) |
| 模型权重 | GPU 服务器 | 即将在 Hugging Face 发布 | [模型权重](#模型权重) |
| 云端 Realtime 接口（可选） | 服务商的服务器 | 该服务商的账号和 API Key | [语音前端](docs/user-guide/voice-frontends.md) |

你的电脑通过 SSH 隧道连到 GPU 服务器（[隧道说明](model_serving/README.md#5-the-ssh-tunnel)），电脑本身不需要 GPU。

## 模型权重

AmphionLive-V1 的四个尺寸（9B、4B、1.7B、0.6B）即将发布在 Hugging Face 组织 [huggingface.co/AmphionLive](https://huggingface.co/AmphionLive)。服务加载的模型和基础模型见[模型服务文档](model_serving/README.md#3-models)。

## 模型

支持范围按服务和通信协议划分，同一接入层可通过配置选择不同模型，下面并非固定的模型 ID 清单。

| 支持对象 | 接入方式 | 代码支持情况 |
| --- | --- | --- |
| OpenAI Realtime API | WebRTC / WebSocket | 已实现，支持实时语音、打断及工具委派 |
| Azure OpenAI Realtime API | 共用 Realtime 接入层 | 已实现 Azure 协议选项、deployment 路由及 API Key 鉴权；仍需真实 Azure 服务验证 |
| 通义千问 Qwen Audio Realtime（DashScope） | WebSocket | 已实现独立协议适配，包含音频流、服务端 VAD 及工具委派 |
| 自部署 `amphionlive-1` | 自定义全双工 WebSocket | 已实现，支持任务委派和纯语音问答（`amphionlive-1-qa`）两种模式 |
| 其他兼容 Realtime 协议的模型服务 | 自定义服务地址、模型和鉴权 | 可配置接入；具体服务仍需兼容性验证 |
| 其他自定义语音模型 | 注册新的 Frontend Provider | 已提供扩展接口，需要实现对应协议适配 |

未配置前端时，默认通过 ChatGPT 语音登录使用 `gpt-live-1-codex`。
自部署模型通过自身的 yield 机制处理打断，不包含独立 Silero VAD；表中的服务端 VAD 指云端 Qwen 协议功能。
接入和扩展方式见[模型说明](docs/models/README.md)。

## 宿主

| 宿主 | 安装与配置 |
| --- | --- |
| Pi | [Pi 指南](docs/get-started/hosts/pi.md) |
| Claude Code | [Claude Code 指南](docs/get-started/hosts/claude-code.md) |
| Codex CLI | [Codex CLI 指南](docs/get-started/hosts/codex-cli.md) |
| DSH（DeepSeek Harness 桌面应用） | [DSH 指南](docs/get-started/hosts/dsh.md) |
| 浏览器（手机或电脑，通过模型问答） | [浏览器指南](docs/get-started/hosts/web.md) |

![浏览器客户端开始对话前的界面；没有连接模型服务，所以状态显示模型维护中](docs/assets/web-client.zh-CN.png)

<sub>浏览器客户端，截图时没有连接模型服务。</sub>

网页默认中文，页头的 **EN** 可切换成英文。页头和「本机配置」里的 **使用说明** 写了网页、Pi、Claude Code、Codex CLI、DSH 各自怎么开始和停止语音。

音频辅助进程支持 Linux x64 和 macOS arm64。Windows 用户可在启用 WSLg 的 WSL 2 中使用终端宿主。[功能对照](docs/user-guide/features.md) 列出了各宿主的支持情况。

## 如何交互

| 需求 | 示例 |
| --- | --- |
| 开始任务 | “给上传功能加上重试。” |
| 补充要求 | “每次重试也记一条日志。” |
| 修改方向 | “不对，我说的是下载功能。” |
| 取消任务 | “算了，别做了。” |
| 查看进度 | “你现在在做什么？” |
| 打断语音 | 直接开始说话，助手收到打断后停止播放。 |

按键说话、文字输入和智能体通知等功能见[交互开关](docs/user-guide/switches.md)。

## 仓库结构

```text
harness/
  core/            会话核心：任务委派、任务调整、通知和记忆
  controller/      终端宿主的 /live 命令
  hosts/           pi/、claude-code/、codex-cli/、dsh/、web/
  provider/        realtime/、amphionlive1/、codex/
  audio-io/        Rust 音频引擎：采集、回声消除、播放和设备管理
  recording/       会话录制、语音日志和数据集导出
model_serving/
  amphionlive1/    流式推理和批处理模型服务
  conversation/    服务端会话管理
  config/          训练使用的前端协议与基础模型路径
docs/              安装、使用、模型、架构、研究和贡献文档
tests/             交互框架测试；模型测试位于 model_serving/tests/
```

## 研究与文档

AmphionLive 支持全双工语音智能体研究，包括跨模型适用的交互框架改进，以及让对话更自然、更可靠的模型改进。数据集将发布在 [Hugging Face](https://huggingface.co/AmphionLive)。研究定位和贡献方式见[研究指南](docs/research/README.md)。

| 目标 | 文档 |
| --- | --- |
| 安装和使用 | [安装](docs/get-started/install.md)、[语音使用](docs/user-guide/voice.md)、[故障排查](docs/get-started/troubleshooting.md) |
| 配置 | [语音前端](docs/user-guide/voice-frontends.md)、[配置参考](docs/reference/configuration.md) |
| 部署模型 | [模型服务](model_serving/README.md)、[模型说明](docs/models/README.md) |
| 开发 | [架构总览](docs/architecture/overview.md)、[开发指南](docs/contributing/development.md)、[测试](docs/contributing/testing.md) |
| 查找文档和术语 | [文档地图](docs/README.md)、[术语表](docs/glossary.md) |

## 贡献

请先阅读[贡献指南](.github/CONTRIBUTING.md)。

## 引用

AmphionLive 技术报告将发布在 arXiv 上，届时以它的条目替换下面这条。在那之前，请引用本仓库：

```bibtex
@misc{amphionlive2026,
  title        = {AmphionLive: Full-Duplex Voice for Natural Conversation and Real-Time Interaction},
  author       = {{AmphionLive Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/AmphionTeam/AmphionLive}}
}
```

## 许可证

AmphionLive 使用 [MIT 许可证](LICENSE)。第三方组件保留各自的许可证，包括
`harness/hosts/dsh/assets/pet/` 中动画资源的 `LICENSE.dsh-pet`。
