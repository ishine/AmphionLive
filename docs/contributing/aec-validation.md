# AEC diagnostics and interruption validation

Diagnostic tools for AmphionLive, added 2026-11-17. Existing `LIVECODE_*` environment names and the `livecode-voice` binary name remain compatible with the audio package.
The client implementation is a diagnostic candidate, not a demonstrated acoustic fix.

## What this build implements

- Shared live/replay Sonora configuration and residual-echo telemetry every 100 capture blocks (one second of audio), on both WebRTC and raw WebSocket paths.
- `openRawDevices` now honors `recordDir`, records processed user/played assistant tracks, emits playback events and returns the recording epoch. AmphionLive model serving uses this path.
- Optional raw mic, processed mic and exact AEC reference traces. An ordered event log preserves the render/capture call order and per-capture delay hints.
- A bounded background diagnostic writer. Neither file I/O nor Sonora runs in CPAL callbacks. Dropped writer events make the trace invalid; replay rejects it.
- An experimental callback reference that includes device-queue priming, underflow silence and speaker suppression. Reference buffer overruns are reported.
- Fixed delay sweeps, an experimental callback timestamp delay estimate, NS/AGC controls, Sonora's existing HMM transparent mode, and a full processing bypass for headphones.
- Offline replay and annotation-based scoring, with tests for deterministic replay, clocks, mute, reference fidelity, invalid input and corrupted/incomplete recordings.

The existing queued reference, measured and smoothed delay (50 ms until valid timestamps arrive), moderate NS and adaptive AGC remain the defaults. `auto` currently means AEC enabled with Sonora's configured transparent mode; it does not detect the output device or disable AEC based on a guessed headset name. `on` also enables AEC. `off` bypasses AEC, NS, AGC and high-pass processing.

## Build and recording

From the repository root:

```bash
cargo build --release --locked --manifest-path harness/audio-io/crate/Cargo.toml --bins
pnpm --filter @amphionlive/audio-io build
```

Use the updated TypeScript client from this worktree, or explicitly pass the new binary to `new SidecarAudioEngine(binaryPath)`. The updated client also accepts `LIVECODE_AUDIO_BINARY`. An older installed client does not automatically gain this environment override.

Start the host with the following environment, then start the voice session normally. Use a fresh diagnostic directory for every session; existing traces are never truncated.

```bash
export LIVECODE_AUDIO_BINARY="$PWD/harness/audio-io/crate/target/release/livecode-voice"
export LIVECODE_AEC_DIAGNOSTICS_DIR="$PWD/data/aec-speakers-baseline-01"
# Start your usual host using this worktree's audio-io package.
```

Record a baseline first. For a separate candidate session, change the directory and set:

```bash
export LIVECODE_AEC_REFERENCE=callback
export LIVECODE_AEC_DELAY_MODE=fixed
export LIVECODE_AEC_DELAY_MS=50
export LIVECODE_AEC_DIAGNOSTICS_DIR="$PWD/data/aec-speakers-callback-01"
```

`LIVECODE_AEC_DELAY_MODE=measured` retains the existing delay estimate: queued render wait, input/output callback latency and the full capture backlog, smoothed with weight 0.02 and 5 ms hysteresis. Callback-reference mode excludes queued render wait because playback has already consumed that queue. Invalid callback timestamps fall back to the configured hint. Delay stays in 0–500 ms. Setting `LIVECODE_AEC_DELAY_MS` alone selects a fixed calibrated hint; explicitly selecting measured mode uses that value only as the fallback.

Callback reference remains experimental. Device timestamp reports do not measure the acoustic impulse response; resampler delay, clock drift and room acoustics still require recorded calibration.

Additional independent settings: `LIVECODE_NS=off|low|moderate|high|very-high`, `LIVECODE_AGC=on|off`, `LIVECODE_AEC_TRANSPARENT=legacy|hmm`. Use `LIVECODE_AEC=off` only for the headphone comparison. No defaults were chosen by tuning synthetic metrics.

When `recordDir` is supplied without an explicit diagnostic directory, diagnostics go under `recordDir/aec`. Hosts may clean ordinary raw session directories; use the explicit directory when retaining diagnostics for analysis.

## Files and clocks

All PCM is 48 kHz mono signed 16-bit little-endian. The `.f32` files are little-endian floats retaining the exact DSP inputs for replay.

| File | Meaning |
| --- | --- |
| `user_raw.pcm`, `user_raw.f32` | Mic after rate conversion, before Sonora; zeros while muted |
| `user_processed.pcm` | Same capture blocks after Sonora, also zeroed while muted |
| `render_ref.pcm`, `render_ref.f32` | Exact reference blocks passed to Sonora, in render-call order |
| `aec_timing.jsonl` | Global render/capture call order, each stream's block index, monotonic elapsed processing time, delay hint, queue depth and mute state |
| `aec_stats.jsonl` | Native AEC statistics and separate one-second peak windows |
| `aec_manifest.json` | Format, settings and clock/recording limits |
| `aec_complete.json` | Final block counts and diagnostic drop count; written on clean shutdown |

Only the two microphone PCM tracks share sample indices. The reference can have a different length: queued mode may analyze a burst ahead of capture and omit quiet gaps. **Do not pair reference/capture files by sample index.** Replay uses `aec_timing.jsonl` instead. `queueMs` is the producer's device queue depth including pending priming; callback-reference blocks use zero because that queue has already been consumed. It is not an acoustic-delay measurement. The ordinary `assistant.pcm` recording retains its pre-existing alignment heuristic and is not used as the exact replay reference.

Native fields that Sonora 0.2 does not populate remain `null`, including unavailable divergence/aggregated-delay statistics. They are never replaced with fabricated zeroes. The scorer can summarize observed instantaneous delay estimates separately. The `speakerPeak` statistic refers to reference blocks, which in queued mode can precede actual playback.

Capture backlog shedding remains enabled. The diagnostic capture tracks contain processed blocks, not microphone samples already discarded upstream. Mic mute scrubs both diagnostic capture tracks. Because Sonora can retain state from real input during mute, replay across muted regions is explicitly marked as not having exact input. Leave mute off for a controlled acoustic comparison. Reference drops invalidate conclusions about acoustic quality even when the remaining DSP trace can still replay.

## Replay and score

Close the recording session first, then:

```bash
harness/audio-io/crate/target/release/aec_replay data/aec-speakers-baseline-01 data/aec-replay-baseline-01
harness/audio-io/crate/target/release/aec_replay data/aec-speakers-baseline-01 data/aec-replay-gentle-01 LIVECODE_NS=low LIVECODE_AGC=off LIVECODE_AEC_TRANSPARENT=hmm
```

Each output directory must be new. Replay writes PCM, WAV, statistics and a settings/limitation report. It preserves recorded delay hints unless `LIVECODE_AEC_DELAY_MS` is overridden. Changing the live reference source requires a new recording; replay cannot invent the audio the device actually played.

Create labels using the capture clock, excluding warm-up and transition regions:

```json
{"segments":[{"start":5,"end":15,"kind":"echo_only"},{"start":20,"end":25,"kind":"near_only"},{"start":30,"end":40,"kind":"double_talk"}]}
```

The times are examples; annotate the actual session. Python 3 and NumPy are required.

```bash
python3 scripts/audio/score-aec.py data/aec-speakers-baseline-01 labels.json --processed data/aec-replay-gentle-01/user_processed.pcm --output data/score-gentle.json
```

The scorer reports echo-only attenuation/remaining level and available telemetry. A capture-clock `--aligned-reference` enables correlation-delay estimates. The concatenated `render_ref.pcm` is not such a track. A synchronized isolated `--clean-near` enables near-end gain and residual-SNR comparison. Without it, double-talk voice-loss fields remain unavailable: attenuating the mixture does not prove voice preservation. Correlation on noisy/reverberant speech is an estimate with match confidence, not ground truth.

## Separate acoustic ingress from post-yield recovery

A client AEC trace can show whether the user's speech survives processing. It cannot establish that the model understood a new question or resumed correctly after yield. Test the same speech directly over the model's PCM WebSocket as a control, preserving packet timing, checkpoint, Talker and decode settings. Keep input delivery, yield, playback stop and semantic response recovery as separate outcomes. A lower yield threshold can improve stopping while a fixed microphone-energy gate can still reject quiet speech; removing that gate also changes false-stop behavior.

## Remaining validation and rollout criteria

1. Capture matched speaker/headphone sessions: echo-only intervals, near-only speech, and double-talk attempts. Keep input device, output level and distance documented.
2. For acoustic testing target >=20 dB echo reduction or <=-45 dBFS remaining echo, and <=3 dB near-end loss only where clean reference evidence permits that claim. Observe delay stability; unavailable divergence metrics remain unavailable.
3. On the exact same server checkpoint/preset, test clean direct PCM ingress as a control. For each interruption record separately: speech reaches input, speech/yield gate fires, audible old reply stops, new question is understood, new reply begins, semantic answer is correct.
4. Run about 20 barge-ins and 10 minutes of silent-listener assistant speech, on speakers and headphones. Report stop rate/latency, new-reply recovery rate/latency, self-interruptions and ASR/semantic outcomes separately.
5. Reproduce direct-model failures before changing recovery logic or server gates. A client diagnostic build is not evidence of a model-side repair.
6. Only choose new defaults after measured comparisons. Sonora internal near-end detector tuning/forking, real speaker fixture collection, server tuning-set inclusion, training augmentation, live acceptance and a release PR remain pending evidence. The existing public Sonora controls are available for controlled experiments; no unvalidated dependency fork was introduced.
