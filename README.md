# AmphionLive

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AmphionLive-yellow)](https://huggingface.co/AmphionLive)

[English](README.md) | [简体中文](README.zh-CN.md)

**Full-duplex voice for natural conversation and real-time interaction.**

Talk to the coding agent you already use (Pi, Claude Code, Codex CLI or DSH) while it
works, through AmphionLive-V1 on your own GPU.

![One-click setup in Local setup (本机配置): install the plugin into Claude Code, confirm, configured](docs/assets/one-click-setup.gif)

<sub>本机配置, the local setup page: one click installs the voice plugin into a host.</sub>

AmphionLive is a framework for building full-duplex voice experiences. It brings together
speech models, streaming audio and an extensible interaction layer so an assistant can
listen while speaking, respond to interruptions and keep a conversation flowing.

Use it for voice conversations, connect it to tools and agent workflows, or build new
voice applications. It integrates seamlessly with coding agents you already use, letting
you discuss, steer and follow their work through voice. For example:

```text
You:          The deploy keeps failing on staging. Find out why and fix it.
AmphionLive:  On it.
              (the agent reads logs, traces the error, edits a file, runs the tests)
AmphionLive:  A stale lock file from a cancelled run was blocking it.
              I cleared it, and the deploy is green again.
```

## Quick start

```bash
git clone https://github.com/AmphionTeam/AmphionLive.git && cd AmphionLive
./scripts/install.sh                      # dependencies and build; --dry-run shows the steps first
node harness/hosts/web/serve.mjs --open   # opens the local setup page (本机配置)
```

On that page, install the plugin into your host with one click and choose the voice model
and voice; every host reads the same settings. Then type `/live` in the host and talk.
`./scripts/install.sh --host pi|claude|codex|dsh|web` limits the setup to one host.

On networks in mainland China, run `./scripts/install.sh --mirror cn` and see
[mirrors.md](https://github.com/AmphionTeam/AmphionLive/blob/main/docs/get-started/mirrors.md).

![Local setup (本机配置): host plugins, model server status and the shared voice settings](docs/assets/control-center.png)

The page is described in [the browser client guide](docs/get-started/hosts/web.md#本机配置-set-up-every-host-from-the-page).
To install step by step instead, see [from-source.md](docs/get-started/from-source.md); the
short version is below.

### From source by hand

Instead of `install.sh`, with Node.js 22.19+ (or 24+), pnpm 9+ and Rust:

```bash
git clone https://github.com/AmphionTeam/AmphionLive.git && cd AmphionLive
pnpm install && pnpm build
pnpm audio:package          # builds the audio sidecar for this machine
```

Then load the harness into your host as its guide says, and run `/live` to start talking.
[from-source.md](docs/get-started/from-source.md) has every step, including a prompt that
lets a coding agent do the setup for you. To use AmphionLive-V1, start its server first
([model_serving/README.md](model_serving/README.md#quick-start)) and point the `frontend` at it:

```json
{"frontend": {"provider": "amphionlive-1", "websocketUrl": "ws://127.0.0.1:8765", "voice": "serena"}}
```

## Architecture

AmphionLive = **Harness** + **Model**. The harness runs on your computer: you pick one host,
the coding agent you talk to, and AmphionLive gives it a voice. The model runs on a GPU
server, or a cloud Realtime API stands in for it.

```mermaid
flowchart LR
  user(["You: microphone and speaker"])

  subgraph local["Your computer · Harness"]
    direction TB
    hosts["Host and its coding agent, pick one<br/>Pi · Claude Code · Codex CLI · DSH"]
    plugin["AmphionLive plugin in the host<br/>core · controller · frontend"]
    audio["Audio engine sidecar<br/>livecode-voice (Rust)"]
    web["Browser client<br/>and 本机配置 (serve.mjs)"]
  end

  subgraph gpu["GPU server · Model"]
    model["AmphionLive-V1 server<br/>frontend amphionlive-1"]
  end

  subgraph remote["Cloud service (optional)"]
    cloud["Realtime API<br/>instead of the GPU server"]
  end

  user <--> audio
  user <--> web
  audio <-->|"audio frames"| plugin
  plugin <-->|"delegate, steer, cancel /<br/>progress, results, approvals"| hosts
  plugin <==>|"full-duplex WebSocket<br/>over an SSH tunnel"| model
  plugin <-.->|"WebRTC or WebSocket"| cloud
  web <==>|"WebSocket, Q&A mode"| model
  web -.->|"installs the plugin,<br/>writes the shared config"| hosts
```

- The **plugin** loads inside the host. Its core decides which utterances become work for
  the coding agent, steers or cancels that work, and tells the voice model what to say about
  progress. The agent keeps its own model, tools, permissions and plugins.
- The **audio engine** is a Rust sidecar: devices, echo cancellation and the audio stream.
- The **browser client** talks to AmphionLive-V1 in Q&A mode, with no coding agent; its
  local server, `serve.mjs`, also serves 本机配置.
- **AmphionLive-V1** listens and speaks at once over one WebSocket, in 80 ms frames.

[docs/architecture/overview.md](docs/architecture/overview.md) has the layers and packages.

The repository holds both halves:

- **The harness** (`harness/`): an extensible interaction layer, audio engine and host
  integrations, including a browser client and coding-agent plugins. The shared core is
  independent of the host and voice model; connected agents retain their own models,
  tools, permissions and plugins.
- **Model serving** (`model_serving/`): the server for AmphionLive-V1, our own full-duplex speech
  model, which you run on your own GPU.

The training code for AmphionLive-V1 will be published on a dedicated training branch of this
repository (in preparation).

### What runs where

| Part | Runs on | Needs | Set up with |
| --- | --- | --- | --- |
| Host and coding agent (Pi, Claude Code, Codex CLI or DSH): pick one | Your computer | The host, with its own model and account | [Hosts](#hosts) |
| AmphionLive plugin and audio sidecar | Your computer: Linux x64 or macOS arm64 (Windows: WSL 2) | Node.js 22.19+, pnpm; Rust to build the sidecar | `./scripts/install.sh`, then 本机配置, or [from-source.md](docs/get-started/from-source.md) |
| Browser client and 本机配置 | Your computer | Node.js and a browser | [web.md](docs/get-started/hosts/web.md) |
| AmphionLive-V1 server (`amphionlive-1`) | GPU server | Linux, one NVIDIA GPU with 40 GB or more, CUDA 12.8 driver | [model_serving/README.md](model_serving/README.md#quick-start) |
| Model weights | GPU server | Coming soon on Hugging Face | [Model weights](#model-weights) |
| Cloud Realtime API (optional) | The provider's servers | An account and API key with that provider | [voice-frontends.md](docs/user-guide/voice-frontends.md) |

Your computer reaches the GPU server through an SSH tunnel
([model_serving/README.md](model_serving/README.md#5-the-ssh-tunnel)). Nothing on your
computer needs a GPU.

## Model weights

AmphionLive-V1 checkpoints in four sizes (9B, 4B, 1.7B and 0.6B) will be published on
Hugging Face under [huggingface.co/AmphionLive](https://huggingface.co/AmphionLive): coming
soon. [model_serving/README.md](model_serving/README.md#3-models) describes the checkpoint
and the base models the server loads.

## Models

Support is organized by service and wire protocol. These integrations can select different
models through configuration; the table is not a fixed list of individual model IDs.

| Supported service or model | Connection | Support status |
| --- | --- | --- |
| OpenAI Realtime API | WebRTC / WebSocket | Implemented: realtime speech, interruption and tool delegation |
| Azure OpenAI Realtime API | Shared Realtime adapter | Implemented: Azure protocol option, deployment routing and API-key authentication; live Azure validation remains outstanding |
| Qwen Audio Realtime (DashScope) | WebSocket | Implemented: dedicated protocol handling for audio streaming, server-side VAD and tool delegation |
| Self-hosted `amphionlive-1` | Custom full-duplex WebSocket | Implemented: task delegation and voice-only Q&A (`amphionlive-1-qa`) |
| Other Realtime-compatible model services | Configurable endpoint, model and authentication | Configurable through the existing adapter; each service still needs compatibility validation |
| Other custom speech models | Register a frontend provider | Extension interface available; the model's protocol adapter must be implemented |

Without a frontend configuration, the default is `gpt-live-1-codex` through the ChatGPT
voice login. [Models](docs/models/README.md) explains the integration options and how to add one.

## Hosts

| Host | Guide |
| --- | --- |
| Pi | [docs/get-started/hosts/pi.md](docs/get-started/hosts/pi.md) |
| Claude Code | [docs/get-started/hosts/claude-code.md](docs/get-started/hosts/claude-code.md) |
| Codex CLI | [docs/get-started/hosts/codex-cli.md](docs/get-started/hosts/codex-cli.md) |
| DSH (DeepSeek Harness desktop app) | [docs/get-started/hosts/dsh.md](docs/get-started/hosts/dsh.md) |
| Browser (phone or laptop, Q&A with AmphionLive-V1) | [docs/get-started/hosts/web.md](docs/get-started/hosts/web.md) |

![The browser client before a voice session; no model server is connected, so the status reads Model under maintenance](docs/assets/web-client.png)

<sub>The browser client, shown without a model server connected.</sub>

The page is in Chinese by default; **EN** in its header switches it to English. **Guide** in the header and in Local setup shows how to start and stop voice in the page, Pi, Claude Code, Codex CLI and DSH.

Each guide covers installing, configuring and checking that host. The audio sidecar is
built for Linux x64 and macOS arm64; on Windows, run a terminal host in WSL 2 with WSLg.
[features.md](docs/user-guide/features.md) compares the hosts feature by feature.

## Talking to it

| You want to | Say or do |
| --- | --- |
| Start work | "Add a retry to the upload function." |
| Add to the running task | "Also log each retry." |
| Change course | "No, I meant the download function." |
| Stop the task | "Cancel.", "Stop.", "Never mind.", "算了，别做了" |
| Check progress | "What are you doing right now?" |
| Cut the voice off | Start talking; it stops speaking. |

Push-to-talk, typed input, agent notices and the other switches are in
[switches.md](docs/user-guide/switches.md).

## Repository layout

```text
harness/
  core/            session logic every host shares: hand-off, steering, pacing, notices, memories
  controller/      the /live command for the terminal hosts
  hosts/           pi/  claude-code/  codex-cli/  dsh/  web/
  provider/        realtime/ (OpenAI, Azure, Qwen)  amphionlive1/ (our model)  codex/
  audio-io/        the Rust audio sidecar: capture, echo cancellation, playback, devices
  recording/       session recording, voice logs, export of sessions as datasets
model_serving/
  amphionlive1/    the AmphionLive-V1 server: streaming engine, batched engine
  conversation/    server-side conversation handling
  config/          the trained frontend contracts and base-model paths
docs/              get-started/  user-guide/  models/  architecture/  research/  contributing/
tests/             harness tests; model_serving/tests/ holds the model's
```

## Research built on AmphionLive

AmphionLive is a base for research on full-duplex voice agents, from our group and the
community: harness changes that should hold across models, and model changes that make
full-duplex conversation more capable and more natural. Datasets will be released on
[Hugging Face](https://huggingface.co/AmphionLive). [docs/research](docs/research/README.md) explains where your
work fits and how to send it back.

| Paper | Authors | What it adds to AmphionLive |
| --- | --- | --- |
| *Yours here*: add a row in the pull request that brings your work in | | |

## Documentation

| You want to | Start with |
| --- | --- |
| Use it | [Install](docs/get-started/install.md), [your host's guide](#hosts), [talking to AmphionLive](docs/user-guide/voice.md), [troubleshooting](docs/get-started/troubleshooting.md) |
| Configure it | [Switches](docs/user-guide/switches.md), [voice frontends](docs/user-guide/voice-frontends.md), [configuration reference](docs/reference/configuration.md) |
| Serve the model | [model_serving/README.md](model_serving/README.md), [models](docs/models/README.md) |
| Build on it | [Architecture overview](docs/architecture/overview.md), [hosts](docs/architecture/hosts.md), [frontends](docs/architecture/frontends.md), [research](docs/research/README.md) |
| Contribute | [CONTRIBUTING.md](.github/CONTRIBUTING.md), [development](docs/contributing/development.md), [testing](docs/contributing/testing.md) |
| Find any doc or term | [Documentation map](docs/README.md), [glossary](docs/glossary.md) |

## Citation

The AmphionLive technical report will be posted on arXiv, and its entry will replace this
one. Until then, please cite the repository:

```bibtex
@misc{amphionlive2026,
  title        = {AmphionLive: Full-Duplex Voice for Natural Conversation and Real-Time Interaction},
  author       = {{AmphionLive Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/AmphionTeam/AmphionLive}}
}
```

## Contributing

Start with [CONTRIBUTING.md](.github/CONTRIBUTING.md).

## License

AmphionLive is licensed under the [MIT License](LICENSE).
Third-party components retain their respective licenses, including the DSH pet
animations' `LICENSE.dsh-pet` in `harness/hosts/dsh/assets/pet/`.
