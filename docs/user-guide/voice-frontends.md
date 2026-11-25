# Voice frontends

Talk through a voice model other than the default ChatGPT voice login, check which one is
active, and switch back.

Every key and variable named here is defined, with its default, in
[configuration.md](../reference/configuration.md). Installing is in
[install.md](../get-started/install.md), the conversation in [voice.md](voice.md), and
writing a frontend in [architecture/frontends.md](../architecture/frontends.md).

## The voice models LiveCode can use

A frontend connects LiveCode to one voice model, and the `frontend` section of the config
file picks it. Every host reads the same file again at each voice start, so an edit
applies to the next session without restarting the host.

| Voice model | `frontend` section | Transport | Credential |
| --- | --- | --- | --- |
| `gpt-live-1-codex`, the default | none | WebRTC | The ChatGPT account you use for Codex (ChatGPT voice login) |
| OpenAI Realtime (`gpt-realtime-2.1-mini` unless you name another) | `provider` `openai-realtime`, `protocol` `openai-realtime` | WebRTC, or raw PCM over WebSocket | API key |
| Azure OpenAI Realtime | `protocol` `azure-openai-realtime` | WebRTC, or raw PCM over WebSocket | API key, usually in an `api-key` header |
| Qwen Audio Realtime (DashScope) | `protocol` `qwen-audio-realtime` | Raw PCM over WebSocket: 16 kHz up, 24 kHz down | API key |
| FlexiSLM (lab) | `provider` `amphionlive-1` or `amphionlive-1-qa` | Its own raw PCM WebSocket: 16 kHz up, 48 kHz down | None |

## Check which voice model is active

`/live status` in Pi and Claude Code, or `$live status` in Codex CLI, names the frontend
without opening the microphone; DSH has none ([DSH](#dsh)). It does not check the API key:
a bare `/live config` does, in its last line, `key set (<variable>)` or `key missing`.

```text
/live status
# With no frontend section:
# LiveCode · Codex voice (gpt-live-1-codex) · ChatGPT login · no frontend configured
# With a frontend: name, protocol, transport and endpoint (frontend.websocketUrl when set,
# else the base URL), for example
# LiveCode · openai-realtime (configured) · openai-realtime · webrtc · https://api.openai.com/v1
# With a broken file: LiveCode · Frontend configuration is invalid: <reason>
```

## The default: ChatGPT voice login

Without a `frontend` section, LiveCode signs in with the ChatGPT account you use for Codex
and talks to `gpt-live-1-codex` with the voice `cove`; only DSH offers other voices for
it. The account's usage limits apply: when the voice service ends a session after
reporting a usage-limit status, LiveCode's message names it.

LiveCode reads the Codex CLI's `auth.json` in `CODEX_HOME` (by default
`~/.codex/auth.json`), not the system keyring, so sign in with the login stored in a file.
DSH, and the message for a login that could not be renewed, add `--device-auth`.

```bash
codex -c 'cli_auth_credentials_store="file"' login
```

Pi first tries its own `/login openai` (when its token carries a ChatGPT account id), then
`/login openai-codex`, then `auth.json`. LiveCode renews an expiring access token and
writes it back to `auth.json` (owner-only), because each refresh token works once; the
Codex CLI keeps working with the same file. Check: start voice and say something; a
missing login stops the start with `ChatGPT voice login is required` and the command to
run.

## Switch to another voice model

A `frontend` section switches every new session, in every host that reads the file; even
an empty `"frontend": {}` selects `openai-realtime`, which needs an API key. Put it in
your user config, `~/.config/livecode/config.json`: a project's `.livecode.json` may
choose the model and voice, but not the endpoint, the key variable or the auth header
([why](../reference/configuration.md#what-a-project-file-may-not-set)). Write it from a
[vendor recipe](#vendor-recipes), or let `/live config` write it.

### With `/live config`

`/live config` works in Pi and Claude Code, and as `$live config` in Codex CLI; in DSH,
edit the file. Stop voice first: while voice is on, it only answers
`Stop the session before reconfiguring`.

```text
/live config                                        # show the settings, then offer a menu
/live config model                                  # edit one field in a dialog
/live config model qwen-audio-3.1-realtime-plus     # set one field directly
/live config apiKey                                 # enter the key in a dialog
```

It edits the `frontend` section of the file LiveCode would read, named in its first line,
or creates `~/.config/livecode/config.json`. Field names ignore case; the fields it does
not edit ([list](../reference/configuration.md#frontend)), and removing a field, need a
text editor. After each change it prints the change, such as
`LiveCode · transport = websocket`, and the frontend line of `/live status`.

Enter the key in the dialog: it goes to a `.env` beside the config file, never into the
JSON, and a key typed after the command is refused, because the command stays in input
history and the session log. With a project `.livecode.json`, that `.env` is in the
project directory: keep it out of version control, or point `LIVECODE_CONFIG` at your user
config first. In Codex CLI the dialogs need a client with MCP elicitation; without one,
give the field and value in one action and put the key in `~/.config/livecode/.env`
yourself.

## Vendor recipes

Each recipe is a complete `frontend` section for `~/.config/livecode/config.json`; each
field is in [configuration.md](../reference/configuration.md#frontend). Endpoints, model
names and voices are the vendors' own: check them against the vendor's console. Put the
key in the variable `apiKeyEnv` names, exported in your shell or in
`~/.config/livecode/.env`, then check with `/live status` and a bare `/live config` before
you talk.

```bash
# ~/.config/livecode/.env, readable only by you (chmod 600)
OPENAI_API_KEY=<your key>
```

### OpenAI Realtime

```json
{
  "frontend": {
    "provider": "openai-realtime",
    "protocol": "openai-realtime",
    "transport": "webrtc",
    "apiKeyEnv": "OPENAI_API_KEY",
    "model": "gpt-realtime-2.1-mini",
    "voice": "marin"
  }
}
```

`"transport": "websocket"` sends raw PCM over a WebSocket instead. LiveCode applies proxy
variables to WebRTC call setup and sets no proxy of its own for a WebSocket session
([details](../reference/configuration.md#settings)).

### Azure OpenAI Realtime

```json
{
  "frontend": {
    "provider": "openai-realtime",
    "protocol": "azure-openai-realtime",
    "transport": "webrtc",
    "baseUrl": "https://<resource>.openai.azure.com/openai/v1",
    "deployment": "<deployment-name>",
    "authHeader": "api-key",
    "apiKeyEnv": "AZURE_OPENAI_API_KEY"
  }
}
```

Replace the placeholders. LiveCode builds both endpoints from `baseUrl` alone, so it must
include Azure's API path (`/openai/v1` here). This recipe has not been verified against a
live Azure resource.

### DashScope (Qwen Audio Realtime)

```json
{
  "frontend": {
    "provider": "openai-realtime",
    "protocol": "qwen-audio-realtime",
    "transport": "websocket",
    "websocketUrl": "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
    "apiKeyEnv": "DASHSCOPE_API_KEY",
    "model": "qwen-audio-3.0-realtime-plus",
    "voice": "longanqian"
  }
}
```

For a workspace with a host and key of its own, set `websocketUrl` to
`wss://<workspace-host>/api-ws/v1/realtime` and `model` to one the workspace offers, such
as `qwen-audio-3.1-realtime-plus`. Keep `"transport": "websocket"`: without it, LiveCode
tries WebRTC call setup at `baseUrl` (by default OpenAI's). `/live status` then shows
`qwen-audio-realtime · qwen-websocket` and the URL. Qwen's audio format and headers are in
[architecture/frontends.md](../architecture/frontends.md#openai-realtime).

### FlexiSLM (lab)

FlexiSLM is the team's full-duplex research voice model, trained for LiveCode. Its server,
`flexislm_serve`, and its weights are not in this repository and there is no public
endpoint, so you need access to a GPU machine that runs it, in practice as a team member
([access](../recording/README.md#access)). For a server that listens only on that machine's
loopback interface, forward its port and point `websocketUrl` at the local end:

```bash
ssh -N -L 8765:127.0.0.1:8765 <gpu-host>
```

```json
{
  "frontend": {
    "provider": "amphionlive-1",
    "websocketUrl": "ws://127.0.0.1:8765",
    "voice": "serena"
  }
}
```

`amphionlive-1` is delegation mode, which hands coding work to the agent;
`amphionlive-1-qa` answers on its own, with no tools. The speech socket needs no key.
A deployed checkpoint often delegates with no `kind`; routing that call can ask JEV.
In `~/.config/livecode/.env` (mode `600`, not the JSON config):

```bash
LIVECODE_DECISION_TRANSPORT=jev
OPENROUTER_API_KEY=sk-or-...
```

`LIVECODE_DECISION_API_KEY` is used instead when it is set. The model defaults to
`typesafe/jev-1.14` at `https://openrouter.ai/api/v1/systemone`. Without the transport
or the key, the built-in rules decide. Names and the proxy retry are in
[configuration.md](../reference/configuration.md#settings). Voices and ignored fields
are in [configuration.md](../reference/configuration.md#frontend).
Check: `/live status` answers without opening the microphone or connecting, and shows the
unused default protocol:
`amphionlive-1 (configured) · openai-realtime · duplex-websocket · ws://127.0.0.1:8765`.

## Switch back to the ChatGPT voice login

LiveCode uses the ChatGPT voice login whenever the config file it reads has no `frontend`
section.

1. Remove the `frontend` section from that file, or move the file away. Only the first
   file found counts, so check that no other file in the
   [lookup order](../reference/configuration.md#config-files-and-lookup-order) has one.
2. Make sure the [ChatGPT voice login](#the-default-chatgpt-voice-login) exists for this
   host.
3. Start voice again; no host restart is needed. `/live status` reports
   `no frontend configured`.

## Keep several setups

Keep each frontend in a file of its own and choose one when you start the host, such as
`LIVECODE_CONFIG=~/.config/livecode/qwen.json pi`. That file is then your user config too:
remembered switches and `draft.model` are read and written there, and `memories.json` sits
beside it. It must exist, or voice does not start, and the variable belongs in your shell,
not in a `.env` file.

## Host notes

Everything else on this page applies to all four hosts; each host's page has more
([Pi](../get-started/hosts/pi.md), [Claude Code](../get-started/hosts/claude-code.md),
[Codex CLI](../get-started/hosts/codex-cli.md), [DSH](../get-started/hosts/dsh.md)).

| Host | Commands | Project `.livecode.json` | Note |
| --- | --- | --- | --- |
| Pi | `/live status`, `/live config` | Where Pi runs | Pi loads no `.env` itself; LiveCode reads [its own](../reference/configuration.md#api-keys-and-env-files), as in every host |
| Claude Code | The same, with Claude Code's dialogs | Where the Claude Code session runs | |
| Codex CLI | `$live status`, `$live config` | | Only the [listed variables](../reference/configuration.md#codex-cli-passes-only-listed-variables) pass: keep a key under another name in `~/.config/livecode/.env`. No draft mode: a remembered `switches.draft` from another host blocks voice until `$live draft off` |
| DSH | None: edit the file, then start voice again | The DSH process's working directory, not a session's folder | Below |

### DSH

Keep DSH settings in `~/.config/livecode/config.json`. DSH's `/live voice` picks one of
the ChatGPT voice login's voices: with a configured frontend, set `frontend.voice` and
leave `/live voice` alone, since OpenAI, Azure and Qwen ignore the pick and FlexiSLM does
not know those voices. `/live mode` switches between the pet and the plain view, not
FlexiSLM modes; choose the FlexiSLM mode with `frontend.provider`.

## When it does not work

Errors about the config file, a missing key or an unreachable server, with fixes, are in
[troubleshooting.md](../get-started/troubleshooting.md). To keep a failure's details, set
`LIVECODE_LOG` to a file path before starting the host; Codex CLI keeps them in its
session log instead.
