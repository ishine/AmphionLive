# Audio engine

The audio engine owns the microphone and the speaker: it captures, cancels echo, and
carries audio to and from the voice model over WebRTC or as raw PCM for WebSocket
frontends. How a frontend picks its transport is in [frontends.md](frontends.md); build
tools are in [from-source.md](../get-started/from-source.md).

```text
core -> SidecarAudioEngine (src/sidecar.ts) -> stdin/stdout IPC -> livecode-voice (crate/) -> devices, peer
```

## What it is

| Part of `@amphionlive/audio-io` | Duty |
| --- | --- |
| `livecode-voice` (`crate/`) | The Rust sidecar; a separate process, so native audio crashes stay out of the host and any host can drive it |
| `SidecarAudioEngine` (`src/sidecar.ts`) | The TypeScript client; spawns the sidecar on first use and drives it over stdin and stdout |

The package knows nothing about core, the hosts or any frontend; the client satisfies
core's `AudioEngine` interface structurally. Published crates do the work and LiveCode
writes only the glue: `cpal` (devices), `sonora` (echo cancellation, noise suppression,
gain control), `opus`, `webrtc` (the peer connection) and `rubato` (resampling).

`findAudioEngineBinary` takes the binary from the platform package installed as an
optional dependency, `@amphionteam/livecode-voice-<platform>-<arch>`. With none it fails:
"Could not find the audio engine binary for <platform>-<arch>. Reinstall the LiveCode
package so npm adds <package>; in a LiveCode checkout, run pnpm audio:package." The runtime also accepts
`LIVECODE_AUDIO_BINARY` to select a test build without replacing the installed platform package.
See [AEC diagnostics](../contributing/aec-validation.md) for recording and replay.

## Transports

The frontend chooses the transport (`FrontendSetup.transportMode`); the session host sets
it on the client before any device opens.

| Transport mode | Used by | Open request | Microphone to the model | Model to the speaker |
| --- | --- | --- | --- | --- |
| `webrtc` (default) | ChatGPT voice login; `openai-realtime` over WebRTC | `openDevices`, after `offer` | Opus on the peer connection's audio track | Opus over the peer connection |
| `websocket` | `openai-realtime` with `frontend.transport: "websocket"` | `openRawDevices`, `inputSampleRate` 24000 | `audio.input` transport events: 20 ms of base64 PCM16 | `sendData({type: 'audio.play', audio})`: base64 PCM16 at `outputSampleRate` |
| `qwen-websocket` | `openai-realtime` with the Qwen protocol | `openRawDevices`, `inputSampleRate` 16000 | As above, at 16 kHz | As above, 24 kHz |
| `duplex-websocket` | FlexiSLM | `openRawDevices`, `inputSampleRate` 16000 | As above, at 16 kHz | As above, 48 kHz |

`outputSampleRate` is `frontend.outputSampleRate`, else the frontend's own rate, else
24 kHz. Both transports share the device layer, the echo canceller, the level meters and
the microphone and speaker controls. On WebRTC the frontend does its own signaling: it
gets the SDP offer (`createOffer`), posts it to its service and applies the answer
(`applyAnswer`), so the engine never sees the endpoint.

## Modules

```text
crate/src/
  main.rs        tokio entry, request dispatch, lifecycle, the encode-flac command
  ipc.rs         length-prefixed JSON frames, request and response schema
  peer.rs        RTCPeerConnection, local track, non-trickle ICE, the oai-events data channel
  devices.rs     cpal enumeration, input and output streams, lock-free device queues
  audio.rs       the shared Sonora processor, the measured echo delay, levels and controls
  aec.rs         shared DSP configuration, telemetry and bounded diagnostic writer
  bin/aec_replay.rs  ordered offline replay with recorded timing hints
  capture.rs     device -> 48 kHz -> echo cancellation -> Opus -> RTP
  playout.rs     RTP -> Opus decode -> echo reference -> device
  raw.rs         raw PCM capture and paced playout for WebSocket frontends
  recording.rs   user and assistant tracks, playback spans
  virtual_io.rs  virtual devices on one 10 ms clock, for synthetic sessions
  clip.rs        WAV reading and resampling for injectAudio, FLAC encoding
```

Capture and playout share one Sonora `AudioProcessing`, because echo cancellation must see
both what is played (the reference) and what is captured, on different threads.

## IPC protocol (version 3)

Every message is a 4-byte big-endian length and UTF-8 JSON; a request is at most 1 MiB.
A request is `{id, type, ...fields}`, its response echoes the `id`, a failure is
`{id, error}`, and a message without an `id` is an event. The sidecar logs only to stderr.
The version is hard-coded in four places that change together
([public surfaces](overview.md#public-surfaces)).

| Request | Fields | Response |
| --- | --- | --- |
| `hello` | `protocol: 3` | `{id}`. Must come first; another version gets an error and the sidecar exits |
| `listDevices` | `kind`: `input` or `output` | `{id, devices: [{id, name}]}` |
| `offer` | | `{id, sdp}`; creates the peer on the first call |
| `applyAnswer` | `sdp` | `{id}`; needs an offer first |
| `sendData` | `message` | `{id}`. WebRTC: sent on the `oai-events` data channel. Raw: only `{type: 'audio.play', audio}`, anything else is an error; a malformed chunk (invalid base64, odd byte length) is dropped and logged |
| `openDevices` | `inputDeviceId?`, `outputDeviceId?`, `recordDir?`, `virtual?` | `{id}`, plus `clockEpochMs` when recording or virtual. Needs an offer first; replaces whatever devices were open |
| `openRawDevices` | `inputSampleRate` and `outputSampleRate` (each 24000 when omitted), `inputDeviceId?`, `outputDeviceId?`, `virtual?`, `recordDir?` | `{id}`, plus `clockEpochMs` when recording or virtual. Needs no peer; replaces whatever devices were open |
| `injectAudio` | `path` (a WAV file) | `{id, start, end}` in session seconds; virtual devices only |
| `setAudioControls` | `microphoneMuted`, `speakerSuppressed` (both required) | `{id}` |
| `inspectLevels` | | `{id, microphonePeak, speakerPeak}`, the peaks since the last call; or the first device or worker failure as an error |
| `close` | | `{id}`; stops devices and the peer, then the sidecar exits |

| Event | Fields | When |
| --- | --- | --- |
| `transportState` | `state` | The peer connection or data channel changes state |
| `transportData` | `message` | A data-channel message arrives (WebRTC), or the raw capture has a frame (`audio.input`) |
| `transportError` | `message` | The transport failed |
| `audio.aecStats` | native AEC metrics, delay hint, peaks, drop counts | Every 100 processed capture blocks; unavailable metrics are null |
| `playback` | `state` (`started` or `ended`), `at` in session seconds, `truncated` on `ended` | Assistant speech starts or stops, while recording or on virtual devices |

The client maps the first three events to `AudioTransportEvent`s (`state`, `data`,
`error`). `livecode-voice encode-flac <in.pcm> <out.flac>` runs without the protocol: it
converts a recorded track (s16le mono, 48 kHz) to 16 kHz mono 16-bit FLAC.

## Raw PCM transport

`raw.rs` serves the WebSocket frontends.

- **Capture.** Device audio becomes 48 kHz mono, gets the same echo cancellation, noise
  suppression and gain control as on WebRTC (not on virtual devices), and is resampled to
  `inputSampleRate` for the `audio.input` frames (`inputSampleRate / 50` samples, PCM16 LE
  mono). While muted, frames are dropped, not replaced by silence. Capture more than
  160 ms behind skips to the newest audio, as on WebRTC.
- **Playout.** `audio.play` audio is resampled to 48 kHz, given to the echo canceller as the
  reference, converted to the device's rate and channel count, and moved to the device
  queue every 10 ms, topped up to about 120 ms (`PLAYOUT_TARGET_MILLIS`, well under the
  queue's 500 ms). Speech sent faster than real time waits in the pipeline, so a long reply
  is never cut at the queue's capacity, and the echo canceller sees each block when it
  plays. A suppressed speaker drops all queued speech.
- **Recording.** Real and virtual raw devices honor `recordDir`, return `clockEpochMs` and emit playback events. Real devices also retain an ordered AEC diagnostic trace under `recordDir/aec` unless an explicit diagnostics directory is supplied.

## WebRTC pipeline

```text
cpal input callback (10 ms requested) -> 200 ms device queue
  -> mono, resample to 48 kHz -> 10 ms blocks (480 samples)
  -> Sonora: echo cancellation (AEC3), noise suppression, gain control (AGC2), high-pass filter
  -> two blocks per 20 ms Opus frame (32 kbps, in-band FEC) -> RTP

RTP -> sequence check (late and duplicate packets dropped; gaps up to 5 packets concealed)
  -> Opus decode to 48 kHz -> Sonora render analysis (the echo reference)
  -> resample, interleave -> 500 ms queue (primed with 60 ms of silence whenever it runs dry)
  -> cpal output callback (30 ms requested)
```

- Device callbacks only move samples; all processing runs on worker threads.
- A muted microphone sends silence, not nothing: the ChatGPT voice login's server closes a
  session that gets no audio for about 30 s.
- A suppressed speaker drains its queue unplayed; decoded speech still feeds the echo
  reference.
- The callback sizes beat PulseAudio's far larger defaults: 10 ms capture keeps the queue
  from overflowing, and 30 ms playout avoids constant underruns on WSLg and other
  forwarded sinks while staying short enough for prompt barge-in.
- Capture more than 160 ms behind, after a stall, skips to the newest 20 ms and logs it:
  the device queue drops the newest audio when it overflows, so without the skip a stall
  would delay everything after it.
- ICE is not trickled: the offer waits up to 10 s for candidate gathering. Data-channel
  messages are limited to 64 KiB.

## Echo cancellation

The canceller needs the delay from a block's analysis as the reference to its echo in the
capture. `EchoDelay` (`audio.rs`) measures it as the sum of the time a played block waits
in the playout queue after analysis, the output and input latencies cpal reports from
device timestamps, and the time each captured block waits before processing.

- It starts at 50 ms and never exceeds 500 ms. The first measurement applies at once; then
  each block moves the smoothed value by 2 % of the difference (about half a second to
  follow a change).
- The canceller is updated only on a move of 5 ms or more. A change of 25 ms or more goes
  to stderr as `echo delay now <n> ms (playout queue <q>, output <o>, input <i>, capture <c>)`.
- `LIVECODE_AEC_DELAY_MS`, an integer from 0 to 500, replaces the measurement for
  calibration on known hardware. The sidecar reads it from the host's environment when it
  starts, and an invalid value stops it from starting. Headphones avoid echo altogether.

The hosts create the client without a logger, so the sidecar's stderr, delay lines
included, never reaches `LIVECODE_LOG`. `pnpm audio:doctor`
prints it.

## Recording and virtual devices

With `recordDir` on `openDevices` (real devices, WebRTC), the capture worker writes two
tracks there, s16le mono at 48 kHz, one processing block at a time:

- `user.pcm`: the processed microphone signal, and zeros while the microphone is muted or
  push-to-talk is idle.
- `assistant.pcm`: what the speaker played, tapped from the output callback and aligned to
  the microphone by the configured delay (`LIVECODE_AEC_DELAY_MS`, else 50 ms, never less
  than 60 ms), not the measured one ([datasets.md](../recording/datasets.md#how-the-tracks-are-made)
  says what that means for a recording). When the queue drifts more than 40 ms from its
  target, one sample is dropped or repeated.
- `playback` events mark assistant speech spans. A pause under 80 blocks (800 ms) stays
  inside a span, and a span cut by speaker suppression ends `truncated`.

Virtual devices (`virtual: true`, behind `openDevices` or `openRawDevices`) replace the
microphone and speaker with one 10 ms clock, for synthetic dataset runs
([datasets.md](../recording/datasets.md)). WAV files queued with `injectAudio` are the only
microphone audio, played back to back after what is already queued; capture skips echo
cancellation, noise suppression and gain control; playout drains in real time; and with
`recordDir` both tracks share one timeline.

## Failures and recovery

- **Sidecar exit.** The client emits a `closed` transport state and rejects every pending
  request. The ChatGPT voice login and `openai-realtime` end the session on it. FlexiSLM
  ignores it: the next request starts a fresh sidecar with no devices open, which answers
  level polls with silence. Only a level poll in flight at the exit fails and sends core
  into device recovery; otherwise the FlexiSLM session goes on without audio.
- **Device loss.** A device or worker error (a device unplugged, Bluetooth dropped) is kept
  and returned by the next `inspectLevels`. Core reopens the devices, or ends a recorded
  session at once ([behavior constants](voice-interaction.md#behavior-constants)); when
  reopening fails, the session ends with "Audio unavailable".
- **Invalid IPC.** A response the client cannot parse kills the sidecar and is reported as
  "Audio engine returned invalid IPC".

## Building and packaging

The prerequisites and their install commands are in
[from-source.md](../get-started/from-source.md#1-system-packages); the minimum Rust is
`rust-version` in `crate/Cargo.toml`. CPAL reaches PulseAudio (PipeWire's Pulse server
and WSLg included) through the pure-Rust `pulseaudio` crate, so the build does not need
the `libpulse-dev` the release job installs, and a missing `/dev/snd` on WSL is fine when
the WSLg PulseAudio socket is reachable.

```bash
pnpm audio:package   # expect: "Staged @amphionteam/livecode-voice-<platform>-<arch> from ..."
pnpm audio:doctor    # expect: "Open http://127.0.0.1:<port> in a browser, then click ..."
```

`pnpm audio:package` (`scripts/stage-audio-platform.mjs --build`) builds and stages the
release binary ([development.md](../contributing/development.md#build)); on Linux it points
`PKG_CONFIG` at `/usr/bin/pkg-config` so a conda environment cannot shadow the system ALSA
metadata. A platform package builds only on its own platform: the staging script refuses
other targets, and the Opus library (`opusic-sys`, built with CMake) and `ring` compile C
for the target machine. The two, `linux-x64` and `darwin-arm64`, are workspace packages
under `harness/audio-io/npm/` that declare the binary under `bin` so npm keeps it
executable.

A new platform joins `optionalDependencies` only once its workspace package exists or it
is published: pnpm drops unresolvable entries from the lockfile, and CI's
`pnpm install --frozen-lockfile` then fails. Release builds and publishing are in
[releasing.md](../contributing/releasing.md).

### Crate notes

- The crate pins `webrtc` 0.17.2. Remote audio arrives through the `on_track` callback, and
  codecs come from `register_default_codecs()`.
- `cpal` 0.18's `build_input_stream` takes an extra timeout argument, and `description()`
  returns a struct.
- Sonora works on deinterleaved `f32` in 10 ms blocks at 48 kHz.
- `rubato` 5 takes `audioadapter` buffer views, not slices.

## Verification

| Check | Covers |
| --- | --- |
| `cargo test --manifest-path harness/audio-io/crate/Cargo.toml` | Echo delay tracking, Opus decode and concealment, raw playout pacing and suppression, recording alignment, virtual clock, IPC schema |
| `pnpm audio:doctor` | Two-way Opus over WebRTC with a browser peer, levels, controls and the echo reference; no ChatGPT account |

`cargo clippy`, the handshake (`node scripts/audio-engine-handshake.mjs <binary>`) and
`pnpm package:check`, with what each check needs, are in
[testing.md](../contributing/testing.md#checks); CI runs none of the Rust checks
([what CI does not check](../contributing/testing.md#what-ci-does-not-check)).

To run the doctor, open the printed URL, lower the system volume, and press **Start
diagnostic**; each check turns green as tone and microphone audio cross the connection. Run
it first when WSLg devices enumerate but streams or UDP candidates fail: it separates media
problems from account problems. It exercises only the WebRTC path; the raw transport has
unit tests but no end-to-end media check. Calibrating echo cancellation on external
speakers is an open acceptance item on the
[roadmap](https://github.com/users/petrichor20211/projects/2/views/1).
