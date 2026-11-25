# Configuration reference

Every setting LiveCode reads, with its default, and where each host keeps its data. Setup
steps are in [voice-frontends.md](../user-guide/voice-frontends.md), what each switch does
in [switches.md](../user-guide/switches.md), and error fixes in
[troubleshooting.md](../get-started/troubleshooting.md).

## Config files and lookup order

LiveCode keeps its settings in one JSON file, read at each voice start and for
`/live status` and `/live config`, so an edit applies to the next session without a host
restart. The first of these that applies wins:

1. `$LIVECODE_CONFIG`, whenever the variable is set, resolved against the working
   directory. The file must exist: a missing one stops voice with
   `Cannot read LiveCode JSON configuration: <path>` instead of falling through.
2. `.livecode.json` in the working directory: the project file. A repository can ship one,
   so it may not set where your key is sent.
3. `~/.config/livecode/config.json`: the user file.

With none, LiveCode runs on defaults: the ChatGPT voice login and every switch at its
default. The working directory is the process's: where Pi runs, the Claude Code session's
directory, where Codex CLI starts LiveCode's MCP server, or the DSH process's own
directory, not a DSH session's folder.

### The active config and the user config

The file found above is the active config. Some settings come only from the user config
(`$LIVECODE_CONFIG`, else `~/.config/livecode/config.json`), never a project file, so a
repository cannot turn on recording or choose your draft model.

| Setting | Read from |
| --- | --- |
| `frontend` | The active config |
| `switches`, `draft` | The user config |
| `memories.json` | The directory of the user config |
| The `.env` that `/live config apiKey` writes | The directory of the file `/live config` edits: the active config, or the user config when no file exists yet |

With a project `.livecode.json`, the frontend comes from it and `/live config` edits it;
the switches still come from your user config.

### What a project file may not set

`baseUrl`, `websocketUrl`, `apiKeyEnv` and `authHeader` (the endpoint fields) decide where
your API key is sent, which a cloned repository should not choose, so a `.livecode.json`
in the working directory that sets any of them stops voice:

```text
<path> sets websocketUrl, which decide where your API key is sent. Move them to
~/.config/livecode/config.json, point LIVECODE_CONFIG at the file, or set
LIVECODE_TRUST_PROJECT_CONFIG=1 if you trust this project.
```

A file named by `LIVECODE_CONFIG` counts as your own, even inside a project.
`LIVECODE_TRUST_PROJECT_CONFIG=1` must be in the real environment, not a `.env` file; for
the same reason, a `LIVECODE_REALTIME_BASE_URL` from a `.env` in the working directory is
ignored unless the project is trusted. `/live config` writes an endpoint field into a
project file when asked, warning that it will be refused at session start. Every other
`frontend` key is allowed in a project file; `switches` and `draft` there are accepted and
ignored.

### File format

| Rule | Detail |
| --- | --- |
| Keys | One JSON object with `frontend`, `switches`, `draft`, and the legacy `backend`, `audio` and `transcriptPath` |
| Unknown keys | Stop voice instead of being ignored: `Unknown LiveCode configuration field: <key>` at the top level, `Unknown configuration field: <section>.<key>` in a section |
| Values | Strings in a section non-empty (the top-level `transcriptPath` any string); switches `true` or `false`; `outputSampleRate` a positive integer; `backend.args` an array of strings |
| Fixed values | `provider`, `protocol`, `transport` and `authHeader`: only the values listed below |
| URLs | `baseUrl` an `http:` or `https:` URL, `websocketUrl` a `ws:` or `wss:` URL, neither with a user name or password |
| Writes | `/live config` and `/live remember` validate the result, keep the other sections and rewrite the whole file as JSON indented by two spaces |

Version note: 0.1.0 does not know `draft` or `switches.draft` and rejects a file with
them; a later `/live remember on` writes `switches.draft`, so a user config shared with a
0.1.0 install stops voice there until you remove that key. 0.1.0 keeps no saved memories.

## Keys

### `frontend`

The `frontend` section chooses the voice model; without it, LiveCode uses the ChatGPT
voice login (`gpt-live-1-codex`). Any `frontend` section, even an empty `{}`, selects the
frontend it names, by default `openai-realtime`, which needs an API key.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `provider` | string | `openai-realtime` | The frontend: `openai-realtime`, `amphionlive-1` (FlexiSLM in delegation mode) or `amphionlive-1-qa` (FlexiSLM without tools). Cannot name the ChatGPT voice login |
| `protocol` | string | `openai-realtime` | Wire protocol of `openai-realtime`: `openai-realtime`, `azure-openai-realtime` or `qwen-audio-realtime`. FlexiSLM ignores it |
| `transport` | `webrtc` or `websocket` | `webrtc` | How `openai-realtime` carries audio: WebRTC, or raw PCM over a WebSocket; `qwen-audio-realtime` needs `websocket`. FlexiSLM ignores it and always uses its own raw PCM WebSocket |
| `promptLanguage` | `en` or `zh` | server default | AmphionLive system prompt language. The web client's 系统提示词语言 setting applies to the next call. |
| `websocketUrl` | `ws:` or `wss:` URL | `<baseUrl>/realtime`, with `wss:` for an `https:` base | WebSocket endpoint. `openai-realtime` adds `?model=<model>` when it has no `model` parameter; FlexiSLM uses it as it is. Required by FlexiSLM, and by `qwen-audio-realtime` unless `baseUrl` is set. Endpoint field |
| `baseUrl` | `http:` or `https:` URL | `$LIVECODE_REALTIME_BASE_URL`, else `https://api.openai.com/v1` | HTTP base: WebRTC call setup posts to `<baseUrl>/realtime/calls`; without `websocketUrl`, also the WebSocket endpoint. Endpoint field |
| `apiKeyEnv` | variable name | `LIVECODE_REALTIME_API_KEY` | Name of the variable that holds the key, never the key. The variable must hold a key, except with FlexiSLM. Endpoint field |
| `authHeader` | `bearer` or `api-key` | `bearer` | `bearer` sends `Authorization: Bearer <key>`; `api-key` an `api-key: <key>` header, as direct Azure access expects. FlexiSLM always uses Bearer when a key is set. Endpoint field |
| `deployment` | string | unset | Azure only (`azure-openai-realtime`): sent in place of `model`, as the session's model and the `?model=` value |
| `model` | string | `$LIVECODE_REALTIME_MODEL`, else `FlexiSLM` for the FlexiSLM frontends, else `gpt-realtime-2.1-mini` | Voice model name; for FlexiSLM only a label in status and logs, since the server owns the model |
| `voice` | string | `$LIVECODE_REALTIME_VOICE`, else `marin` | Output voice. FlexiSLM knows `serena`, `vivian`, `sohee`, `ono_anna` and `ryan`; any other name gets the server's default voice |
| `outputSampleRate` | positive integer, Hz | The frontend's own rate: `24000` for OpenAI and Qwen, `48000` for FlexiSLM | Playout rate for raw PCM transports. Set it only when the model returns another rate: a wrong value plays audio at the wrong speed |
| `transcriptionModel` | string | `gpt-4o-mini-transcribe` | Input transcription in OpenAI and Azure sessions; Qwen does not use it |
| `safetyIdentifier` | string | `$LIVECODE_SAFETY_IDENTIFIER`, else unset | Sent as the `openai-safety-identifier` header, on WebRTC call setup only |

`/live config` edits `provider`, `model`, `voice`, `protocol`, `transport`, `websocketUrl`
and `baseUrl`, and writes the key to a `.env` file, never the JSON; other keys need a text
editor. In Pi, Claude Code and Codex CLI, `/live voice` overrides `voice` for any
configured frontend, and `/live mode`, `/live qa` and `/live delegation` override a
FlexiSLM `provider`, until the host restarts and without changing the file
([DSH](../user-guide/voice-frontends.md#dsh) differs). Defaults live in
`harness/provider/realtime/src/config.ts`; the output rates come from the audio engine
for OpenAI (`harness/audio-io/src/sidecar.ts`) and from the frontends for Qwen
(`harness/provider/realtime/src/provider.ts`) and FlexiSLM
(`harness/provider/amphionlive1/src/flexislm.ts`).

### `switches`

The switches `/live remember on` keeps across restarts
([what each does](../user-guide/switches.md)), read and written by Pi, Claude Code and
Codex CLI and ignored by DSH. It is read only from the user config, only when `remember`
is `true`, and shared by every host. The hosts write it: edit it by hand only to reset a
value.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `remember` | boolean | `false` | `/live remember on` writes the section with every switch's current value and updates it on each change; `/live remember off` removes the whole section. Without `"remember": true` the other keys are ignored |
| `notify` | boolean | `false` | Agent notices: the coding agent may remind you or report by voice |
| `ptt` | boolean | `false` | Push-to-talk |
| `draft` | boolean | `false` | Draft mode. Codex CLI has none: while this is `true`, it refuses to start voice until you run `$live draft off` |
| `text` | boolean | `true` | Typed input goes to the voice model while voice is on, when the frontend accepts it |
| `record` | boolean | `false` | Record every session as a dataset (internal) |
| `ondemand` | boolean | `false` | Connect only when needed: with agent notices on, voice connects for each message and closes once quiet. Set in `/live setup`, with no command of its own |

The hosts read the section once, when LiveCode loads; if the user config cannot be read
then, the switches start at their defaults and the reason goes to the diagnostics log
(`LIVECODE_LOG`, or Codex CLI's session log). While `remember` and `notify` are both on,
Claude Code keeps an `autostart` file in its data directory, so the say tool is there from
a session's start.

### `draft`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model` | string | Pi: the session's model; Claude Code: `haiku` | The host model that cleans up spoken requests in draft mode. Pi: `provider/model` as Pi's model registry names it; a name this Pi lacks gets one warning, and drafts use the session's model. Claude Code: a model alias or id it accepts. Codex CLI and DSH have no draft mode and ignore it |

`draft.model` is read from the user config once, when LiveCode loads, so a change applies
after a host restart.

### Legacy sections

`backend` (`command`, `args`, `cwd`, `threadId`), `audio` (`binaryPath`, `inputDeviceId`,
`outputDeviceId`) and the top-level `transcriptPath` pass validation, but nothing reads
them. Pick the microphone and speaker with `/live devices`, which keeps the choice until
the host restarts. The audio engine binary always comes from the
`@amphionteam/livecode-voice-<platform>-<arch>` package installed with LiveCode (in a
checkout, the one `pnpm audio:package` stages).

## API keys and .env files

A frontend's key comes from the variable `frontend.apiKeyEnv` names, by default
`LIVECODE_REALTIME_API_KEY`. Hosts load no `.env` file of their own, so at each voice
start LiveCode merges these, an earlier source winning, and within one file the first
definition of a name:

1. The real environment of the host process: a variable exported in your shell beats every
   file.
2. `~/.config/livecode/.env`, always, whichever config file is active.
3. `.env` beside the active config file.
4. `.env` in the working directory.

| Topic | Rule |
| --- | --- |
| Format | `NAME=value` per line, optionally after `export`; matching single or double quotes around a value removed; in an unquoted value, `#` after a space starts a comment; other lines skipped |
| What a `.env` may set | Only the frontend's variables: the key variable, `LIVECODE_REALTIME_BASE_URL` ([limits](#what-a-project-file-may-not-set)), `LIVECODE_REALTIME_MODEL`, `LIVECODE_REALTIME_VOICE`, `LIVECODE_SAFETY_IDENTIFIER`. Every other variable here, `LIVECODE_CONFIG` included, goes in the real environment before the host starts |
| `/live config apiKey` | Asks in a dialog and writes `<NAME>=<value>` to the `.env` beside the file `/live config` edits, replacing an earlier line for that name; creates it owner-only (`0600`) and resets that mode on every write; sets the variable in the running host; quotes a value with surrounding spaces or a `#` after a space; refuses one with a line break |
| Permissions | Not checked on read: `chmod 600` a `.env` you create by hand |
| Codex CLI | Keep a key not in the [listed variables](#codex-cli-passes-only-listed-variables) in `~/.config/livecode/.env` |

## Saved memories

`memories.json` sits beside the user config (`~/.config/livecode/memories.json` by
default, or beside the file `LIVECODE_CONFIG` names), shared by all four hosts. It is a
JSON array of one-line strings:

```json
["Prefers pnpm over npm", "The staging branch is called next"]
```

- Only FlexiSLM in delegation mode, the one frontend with a memory tool, loads and saves
  memories: it gets the list at each voice start and adds or removes an entry when you ask
  ([voice.md](../user-guide/voice.md#saved-memories)).
- You can edit it by hand: each entry is read as one line with single spaces, empty and
  duplicate entries are dropped, and a byte-order mark is accepted. A file that is not a
  JSON array of strings does not stop voice: the session starts without memories, and a
  warning names the problem.
- LiveCode writes the whole file to `memories.json.<pid>.tmp` and renames it into place,
  with your default permissions, not owner-only.

## Environment variables

Set these in the environment the host starts with. In Codex CLI, only the
[listed variables](#codex-cli-passes-only-listed-variables) reach LiveCode.

### Settings

| Variable | Default | Hosts | Meaning |
| --- | --- | --- | --- |
| `LIVECODE_CONFIG` | unset: the [lookup order](#config-files-and-lookup-order) | all | The config file to use; it must exist when voice starts. Also the user config: remembered switches and `draft.model` are read there, `memories.json` sits beside it, and `/live config` edits it |
| `LIVECODE_TRUST_PROJECT_CONFIG` | unset | all | `1` lets a project `.livecode.json` set endpoint fields, and a `.env` in the working directory set `LIVECODE_REALTIME_BASE_URL`. Real environment only |
| `LIVECODE_REALTIME_API_KEY` | unset | all | The key when `frontend.apiKeyEnv` is unset; `/live config apiKey` saves under this name. FlexiSLM sends it as a Bearer token when set |
| `LIVECODE_DECISION_TRANSPORT` | unset: rules only | all | `jev` asks OpenRouter System One how to route a FlexiSLM `delegate` that omitted `kind`. Any other value, including unset, keeps the rules. Read from the shell or from `~/.config/livecode/.env` |
| `LIVECODE_DECISION_API_KEY` | unset | all | Key for that JEV call. `OPENROUTER_API_KEY` is used when this is unset. Put the key in `~/.config/livecode/.env`, not in `config.json`. A shell export wins over the file |
| `OPENROUTER_API_KEY` | unset | all | Fallback key for `LIVECODE_DECISION_API_KEY`. Same file |
| `LIVECODE_DECISION_URL` | `https://openrouter.ai/api/v1/systemone` | all | System One endpoint. A direct call that returns "Request path cannot be relayed", or does not answer, is retried once through `HTTPS_PROXY` or the macOS system proxy. After that retry succeeds, later questions use the proxy |
| `LIVECODE_DECISION_MODEL` | `typesafe/jev-1.14` | all | Decision model. A missing key, a timeout, or a confidence below 0.6 leaves the rules in charge |
| The variable `frontend.apiKeyEnv` names, such as `OPENAI_API_KEY`, `AZURE_OPENAI_API_KEY` or `DASHSCOPE_API_KEY` | unset | all | The frontend's key; required unless the frontend is FlexiSLM |
| `LIVECODE_REALTIME_BASE_URL` | `https://api.openai.com/v1` | all | `frontend.baseUrl` when the file leaves it unset; ignored from a `.env` in the working directory of an untrusted project |
| `LIVECODE_REALTIME_MODEL` | `gpt-realtime-2.1-mini` | all | `frontend.model` when the file leaves it unset; also replaces the FlexiSLM label |
| `LIVECODE_REALTIME_VOICE` | `marin` | all | `frontend.voice` when the file leaves it unset |
| `LIVECODE_SAFETY_IDENTIFIER` | unset | all (Codex CLI: from a `.env` file only) | `frontend.safetyIdentifier` when the file leaves it unset |
| `LIVECODE_LOG` | unset: no log file | Pi, Claude Code, DSH | File diagnostics are appended to, with timestamps; read once when LiveCode loads, so set it before the host starts. No effect in Codex CLI, whose diagnostics go to the session log as `diagnostic` entries |
| `LIVECODE_PTT_KEY` | `f8` in Pi, `F8` in DSH | Pi, DSH | Push-to-talk key. Pi: a Pi key id such as `f9`. DSH: `F1` to `F12` in any case; anything else gets a warning and keeps `F8` |
| `LIVECODE_AEC_DELAY_MS` | unset: measured, starting at 50 ms | all | Fixes the echo canceller's delay instead of measuring it: an integer from 0 to 500 (ms). Any other value stops the audio engine as it starts, so voice does not start. Recordings align the two tracks by it, 50 ms when unset |
| `LIVECODE_RECORD_DIR` | per host, see [Where LiveCode stores data](#where-livecode-stores-data) | all | Where `/live record` writes datasets and recording exports (internal) |
| `LIVECODE_EXPORT_DIR` | per host | Claude Code, Codex CLI, DSH | Where `/live export` writes (internal); Pi ignores it |
| `LIVECODE_CLAUDE_DIR` | `~/.claude/livecode` | Claude Code | LiveCode's Claude Code data directory: session logs, the `autostart` file, recordings and exports |
| `LIVECODE_CLAUDE_NODE` | `node` on `PATH` | Claude Code | The Node.js executable that starts LiveCode's host process |
| `LIVECODE_CODEX_DIR` | `$CODEX_HOME/livecode` | Codex CLI | LiveCode's Codex CLI data directory: session logs, hook context, endpoints, recordings and exports |
| `CODEX_HOME` | `~/.codex` | all | Where the ChatGPT voice login's `auth.json` is read and renewed; in Codex CLI, also the parent of LiveCode's data directory |
| `PI_CODING_AGENT_DIR` | `~/.pi/agent` | Pi | Only where `/live export` looks for Pi sessions (`<dir>/sessions`); recordings and exports do not follow it |
| `CLAUDE_CONFIG_DIR` | `~/.claude` | Claude Code | Only where exports (`/live export`, and a recording's export) find Claude Code's transcript when the session log does not name it (`<dir>/projects/*/<session-id>.jsonl`); LiveCode's own data directory does not follow it |
| `DSH_HOME` | `~/.dsh` | DSH | Parent of the default export directory only; recordings and the pet position stay under `~/.dsh` |
| `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, in either case | unset | all | Proxy for WebRTC call setup: the ChatGPT voice login, and OpenAI or Azure over WebRTC. WebSocket sessions (Qwen, OpenAI or Azure over WebSocket, FlexiSLM) get no proxy of LiveCode's own and use the host process's network setup. The JEV call is separate: a direct failure is retried once through `HTTPS_PROXY` or the macOS system proxy |
| `ALL_PROXY`, in either case | unset | Pi | Fallback proxy for the ChatGPT voice login's call setup, only when Pi forwards it with the credential of its own `/login` |

### Set by LiveCode or the host (internal)

Do not set these; they are listed for readers of the code.

| Variable | Default | Hosts | Meaning |
| --- | --- | --- | --- |
| `LIVECODE_CLAUDE_HOST` | `<plugin>/dist/host.js` in a package, `<plugin>/../dist/src/host.js` in a checkout | Claude Code | The host script the Claude Code plugin runs. For development only. |
| `LIVECODE_CLAUDE_SOCKET` | `$TMPDIR/livecode-claude-<pid>-<random>.sock` | Claude Code | The socket the host process listens on. Tests set it. |
| `USERPROFILE`, `HOME` | system | Claude Code | The plugin finds `~/.claude/livecode` from these when `LIVECODE_CLAUDE_DIR` is unset; `USERPROFILE` wins. |
| `TMPDIR` | system | Claude Code, Codex CLI | Parent of the host socket (Claude Code) and of each session's hook socket (Codex CLI). |
| `LIVECODE_DESKTOP_ORIGIN`, `LIVECODE_DESKTOP_TOKEN` | set by LiveCode | DSH | Address and token of the local bridge, passed to the desktop window process. The window deletes the token from its environment after reading it. |
| `DSH_DESKTOP_NODE_EXECUTABLE` | set by DSH | DSH | LiveCode opens its desktop window only when DSH runs under Electron or sets this variable. |
| `ELECTRON_RUN_AS_NODE` | none | DSH | Removed from the desktop window's environment so Electron starts as an app. |
| `LIVECODE_RECORD_MAX_BYTES` | none | Codex CLI | Listed in the Codex CLI plugin's variables, but nothing reads it. DSH's 64 KiB limit on one voice-history record is a constant in `harness/hosts/dsh/src/voice-protocol.ts`. |

### Development and lab tools (internal)

| Variable | Default | Hosts | Meaning |
| --- | --- | --- | --- |
| `LIVECODE_AUDIO_BINARY` | the debug build the script makes | `pnpm audio:doctor` | Audio engine binary to test; a path argument wins. Voice sessions ignore it. |
| `PKG_CONFIG` | set to `/usr/bin/pkg-config` on Linux when that file exists | `pnpm audio:package`, `pnpm audio:doctor` | `pkg-config` for the Rust build; the scripts override any value you set. |
| `LIVECODE_TEST_CODEX` | `codex` | `scripts/codex-cli-host-smoke.mjs` | Codex CLI executable for the package smoke test. |
| `PORT`, `AMPHIONLIVE_MODEL_URL` | `8790`, `ws://127.0.0.1:8765` | `harness/hosts/web/serve.mjs` | The browser client's local port and the model server it forwards to; `--port` and `--model` win ([web.md](../get-started/hosts/web.md)). |

### Codex CLI passes only listed variables

Codex CLI starts LiveCode's MCP server with only the environment variables that
`harness/hosts/codex-cli/plugin/.mcp.json` lists:

```text
CODEX_HOME  LIVECODE_CODEX_DIR  LIVECODE_CONFIG  LIVECODE_TRUST_PROJECT_CONFIG  LIVECODE_LOG
LIVECODE_RECORD_DIR  LIVECODE_RECORD_MAX_BYTES  LIVECODE_EXPORT_DIR  LIVECODE_AEC_DELAY_MS
LIVECODE_REALTIME_API_KEY  LIVECODE_REALTIME_BASE_URL  LIVECODE_REALTIME_MODEL
LIVECODE_REALTIME_VOICE  OPENAI_API_KEY  AZURE_OPENAI_API_KEY  DASHSCOPE_API_KEY
HTTPS_PROXY  HTTP_PROXY  ALL_PROXY  NO_PROXY  https_proxy  http_proxy  all_proxy  no_proxy
```

Anything else, such as a key under another name or `LIVECODE_SAFETY_IDENTIFIER`, never
reaches LiveCode in Codex CLI: put it in `~/.config/livecode/.env`, which LiveCode always
reads. That includes the JEV settings `LIVECODE_DECISION_TRANSPORT`,
`LIVECODE_DECISION_API_KEY`, `OPENROUTER_API_KEY`, `LIVECODE_DECISION_URL` and
`LIVECODE_DECISION_MODEL`.

## Where LiveCode stores data

Paths are the defaults; the last column names what moves each one. Recording and export
formats are in [lab/datasets.md](../recording/datasets.md).

### Every host

| Data | Location | Override |
| --- | --- | --- |
| Settings | `~/.config/livecode/config.json`, or a project's `.livecode.json` | `LIVECODE_CONFIG` |
| API keys | `~/.config/livecode/.env`, and a `.env` beside the active config | `LIVECODE_CONFIG` moves the second |
| Saved memories | `~/.config/livecode/memories.json` | `LIVECODE_CONFIG` (its directory) |
| ChatGPT voice login | `~/.codex/auth.json`: read, and rewritten owner-only when LiveCode renews the token; `auth.json.livecode.lock` beside it while renewing | `CODEX_HOME` |
| Diagnostics | The file `LIVECODE_LOG` names, none when unset; in Codex CLI, the session log instead (see below) | `LIVECODE_LOG` |

### Pi

| Data | Location | Override |
| --- | --- | --- |
| Session records | Inside Pi's own session file, as `livecode-*` entries | none |
| Recordings (internal) | `~/.pi/agent/livecode-recordings/`: datasets, each recording's export with its full-length tracks, and `raw/<stamp>/` until the export finishes | `LIVECODE_RECORD_DIR` |
| Exports (internal) | `~/.pi/agent/livecode-exports/`: `<session-id>.json`, plus `<session-id>.voice.jsonl` and `<session-id>.agent.jsonl` when they have samples | none; `LIVECODE_EXPORT_DIR` does not apply |
| Sessions `/live export` offers | `~/.pi/agent/sessions/` | `PI_CODING_AGENT_DIR` |

### Claude Code

| Data | Location | Override |
| --- | --- | --- |
| Session logs | `~/.claude/livecode/sessions/<session-id>.jsonl`, owner-only, created once voice is used in the session | `LIVECODE_CLAUDE_DIR` |
| Autostart marker | `~/.claude/livecode/autostart`, present while `remember` and `notify` are on | `LIVECODE_CLAUDE_DIR` |
| Recordings (internal) | `~/.claude/livecode/recordings/` | `LIVECODE_RECORD_DIR`, or `LIVECODE_CLAUDE_DIR` |
| Exports (internal) | `~/.claude/livecode/exports/` | `LIVECODE_EXPORT_DIR`, or `LIVECODE_CLAUDE_DIR` |
| Claude Code transcript that exports read | `~/.claude/projects/*/<session-id>.jsonl` | `CLAUDE_CONFIG_DIR` |
| Host process output | Claude Code's debug log | none |
| Host socket | `$TMPDIR/livecode-claude-<pid>-<random>.sock`, removed on exit | `LIVECODE_CLAUDE_SOCKET` |

### Codex CLI

Everything under `~/.codex/livecode` moves with `LIVECODE_CODEX_DIR`, or with `CODEX_HOME`
when `LIVECODE_CODEX_DIR` is unset.

| Data | Location | Override |
| --- | --- | --- |
| Session logs, with diagnostics | `~/.codex/livecode/sessions/<thread-id>.jsonl`, owner-only | `LIVECODE_CODEX_DIR` |
| Hook context | `~/.codex/livecode/plugin/context/<session-id>.json`, written at each session start and not deleted | `LIVECODE_CODEX_DIR` |
| Session endpoints | `~/.codex/livecode/plugin/endpoints/<session-id>.json`, removed at shutdown | `LIVECODE_CODEX_DIR` |
| Hook socket | `$TMPDIR/lc-codex-<random>/hook.sock`, owner-only, removed at shutdown | none |
| Recordings (internal) | `~/.codex/livecode/recordings/` | `LIVECODE_RECORD_DIR` |
| Exports (internal) | `~/.codex/livecode/exports/`: `<thread-id>-<time>.json`, `.voice.jsonl` and `.agent.jsonl`, owner-only, never overwritten | `LIVECODE_EXPORT_DIR` |

### DSH

| Data | Location | Override |
| --- | --- | --- |
| Session records | Inside the DSH session's own event log, as `live-export-log` records. Once a session has used LiveCode, they include the full model requests of its later turns, whether or not recording is on. | none |
| Recordings (internal) | `~/.dsh/livecode-recordings/`: datasets, `<id>.dsh-session.jsonl`, and `raw/<stamp>_<id>/` until the exports finish | `LIVECODE_RECORD_DIR`; DSH expands `~` and takes a relative path from your home folder |
| Exports (internal) | `~/.dsh/livecode-exports/`, owner-only | `LIVECODE_EXPORT_DIR`, expanded as for recordings, or `DSH_HOME` |
| Desktop pet position | `~/.dsh/livecode-desktop/position.json` | none; `DSH_HOME` does not apply |

To remove everything LiveCode keeps, delete these paths after uninstalling;
[install.md](../get-started/install.md) covers uninstalling the packages, and
[from-source.md](../get-started/from-source.md#uninstall) a source install.
