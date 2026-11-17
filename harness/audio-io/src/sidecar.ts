import {execFile, spawn, type ChildProcess} from 'node:child_process';
import {createRequire} from 'node:module';
import {promisify} from 'node:util';

const require = createRequire(import.meta.url);
const PROTOCOL_VERSION = 3;

export interface AudioDevice {
  id: string;
  name: string;
}

export interface DeviceSelection {
  inputDeviceId?: string;
  outputDeviceId?: string;
  /** Record both tracks here as `user.pcm` and `assistant.pcm` (s16le mono, 48 kHz). */
  recordDir?: string;
}

export interface AudioLevels {
  microphonePeak: number;
  speakerPeak: number;
}

/** One second of AEC telemetry; null means the library did not report a metric. */
export interface AecStats {
  type: 'audio.aecStats';
  at: number;
  enabled: boolean;
  delayHintMs: number;
  delayMs: number | null;
  delayMedianMs: number | null;
  delayStandardDeviationMs: number | null;
  echoReturnLoss: number | null;
  echoReturnLossEnhancement: number | null;
  divergentFilterFraction: number | null;
  residualEchoLikelihood: number | null;
  residualEchoLikelihoodRecentMax: number | null;
  rawMicrophonePeak: number;
  microphonePeak: number;
  speakerPeak: number;
  referenceDroppedSamples: number;
  diagnosticDroppedEvents: number;
}

/**
 * Media transport the engine should use. The raw PCM modes open devices
 * directly and exchange `audio.input`/`audio.play` frames instead of tracks.
 */
export type AudioTransportMode = 'webrtc' | 'websocket' | 'qwen-websocket' | 'duplex-websocket';

export type AudioTransportEvent =
  | {type: 'state'; state: string}
  | {type: 'data'; message: unknown}
  | {type: 'error'; message: string};

/** A span of assistant speech on the virtual clock, in session seconds. */
export type PlaybackEvent =
  | {state: 'started'; at: number}
  | {state: 'ended'; at: number; truncated: boolean};

/** Where an injected clip sits on the virtual clock, in session seconds. */
export interface InjectedSpan {
  start: number;
  end: number;
}

interface Response {
  id: number;
  error?: string;
  sdp?: string;
  devices?: AudioDevice[];
  microphonePeak?: number;
  speakerPeak?: number;
  clockEpochMs?: number;
  start?: number;
  end?: number;
}

type Frame =
  | Response
  | {
      type: string;
      id?: undefined;
      state?: unknown;
      message?: unknown;
      at?: unknown;
      truncated?: unknown;
    };

/** Drives the Rust audio sidecar over length-prefixed JSON frames on stdin/stdout. */
export class SidecarAudioEngine {
  private child: ChildProcess | null = null;
  private startPromise: Promise<void> | null = null;
  private closing = false;
  private pending = Buffer.alloc(0);
  private requestId = 0;
  private readonly callbacks = new Map<
    number,
    {resolve: (response: Response) => void; reject: (error: Error) => void}
  >();
  private transportListeners: Array<(event: AudioTransportEvent) => void> = [];
  private transportMode: AudioTransportMode = 'webrtc';
  /** Playout rate the active frontend sends; the engine resamples to the device. */
  private outputSampleRate = DEFAULT_OUTPUT_SAMPLE_RATE;
  private controls = {microphoneMuted: false, speakerSuppressed: false};
  private controlQueue: Promise<void> = Promise.resolve();
  private aecStatsListeners: Array<(event: AecStats) => void> = [];
  private playbackListeners: Array<(event: PlaybackEvent) => void> = [];
  private clockEpochMs: number | undefined;

  constructor(
    private readonly binaryPath?: string,
    private readonly log: (message: string) => void = () => undefined
  ) {}

  async listDevices(kind: 'input' | 'output'): Promise<AudioDevice[]> {
    return (await this.request({type: 'listDevices', kind})).devices ?? [];
  }

  async createOffer(): Promise<string> {
    const {sdp} = await this.request({type: 'offer'});
    if (!sdp) throw new Error('Audio engine returned no SDP offer');
    return sdp;
  }

  async applyAnswer(sdp: string): Promise<void> {
    await this.request({type: 'applyAnswer', sdp});
  }

  onTransportEvent(listener: (event: AudioTransportEvent) => void): {
    dispose(): void;
  } {
    this.transportListeners.push(listener);
    return {
      dispose: () => {
        this.transportListeners = this.transportListeners.filter(
          candidate => candidate !== listener
        );
      },
    };
  }

  sendData(message: unknown): void {
    this.request({type: 'sendData', message}).catch(() => {
      this.emitTransport({
        type: 'error',
        message: 'Could not send realtime data',
      });
    });
  }

  async openDevices(selection: DeviceSelection = {}): Promise<void> {
    const {clockEpochMs} = await this.request({
      type: this.transportMode === 'webrtc' ? 'openDevices' : 'openRawDevices',
      ...(this.transportMode === 'webrtc'
        ? {}
        : {
            inputSampleRate: inputSampleRate(this.transportMode),
            outputSampleRate: this.outputSampleRate,
          }),
      ...selection,
    });
    this.clockEpochMs = clockEpochMs;
  }

  setTransportMode(mode: AudioTransportMode, outputSampleRate?: number): void {
    this.transportMode = mode;
    if (mode !== 'webrtc') {
      this.outputSampleRate =
        outputSampleRate && outputSampleRate > 0 ? outputSampleRate : DEFAULT_OUTPUT_SAMPLE_RATE;
    }
  }

  /**
   * With a `recordDir`, the wall-clock time of the first recorded sample in
   * epoch milliseconds: recording times are seconds after it.
   */
  get recordingEpochMs(): number | undefined {
    return this.clockEpochMs;
  }

  /**
   * Opens virtual devices on one 10 ms clock instead of real ones. Microphone
   * audio comes only from `injectAudio`, speech is played out in real time to
   * nowhere, and with `recordDir` both tracks are recorded there as
   * `user.pcm` and `assistant.pcm` (s16le mono, 48 kHz). Resolves to the
   * wall-clock time of the first sample, in epoch milliseconds.
   */
  async openVirtual(recordDir?: string): Promise<number> {
    // A raw PCM frontend (setTransportMode) gets the same clock behind its own transport.
    const {clockEpochMs} = await this.request({
      type: this.transportMode === 'webrtc' ? 'openDevices' : 'openRawDevices',
      ...(this.transportMode === 'webrtc'
        ? {}
        : {
            inputSampleRate: inputSampleRate(this.transportMode),
            outputSampleRate: this.outputSampleRate,
          }),
      virtual: true,
      recordDir,
    });
    if (clockEpochMs === undefined) throw new Error('Audio engine returned no clock epoch');
    this.clockEpochMs = clockEpochMs;
    return clockEpochMs;
  }

  /** Queues a WAV file as microphone speech after anything already queued. */
  async injectAudio(path: string): Promise<InjectedSpan> {
    const {start, end} = await this.request({type: 'injectAudio', path});
    if (start === undefined || end === undefined) {
      throw new Error('Audio engine returned no injected span');
    }
    return {start, end};
  }

  /** Assistant speech spans, reported while recording or on virtual devices. */
  onPlaybackEvent(listener: (event: PlaybackEvent) => void): {dispose(): void} {
    this.playbackListeners.push(listener);
    return {
      dispose: () => {
        this.playbackListeners = this.playbackListeners.filter(candidate => candidate !== listener);
      },
    };
  }

  onAecStats(listener: (event: AecStats) => void): {dispose(): void} {
    this.aecStatsListeners.push(listener);
    return {
      dispose: () => {
        this.aecStatsListeners = this.aecStatsListeners.filter(candidate => candidate !== listener);
      },
    };
  }

  async inspectLevels(): Promise<AudioLevels> {
    const response = await this.request({type: 'inspectLevels'});
    return {
      microphonePeak: response.microphonePeak ?? 0,
      speakerPeak: response.speakerPeak ?? 0,
    };
  }

  async setSpeakerSuppressed(suppressed: boolean): Promise<void> {
    await this.setAudioControls({speakerSuppressed: suppressed});
  }

  async setMicrophoneMuted(muted: boolean): Promise<void> {
    await this.setAudioControls({microphoneMuted: muted});
  }

  /** The sidecar takes both flags in one message, so each update re-sends the pair. */
  private async setAudioControls(
    patch: Partial<{microphoneMuted: boolean; speakerSuppressed: boolean}>
  ): Promise<void> {
    const update = this.controlQueue.then(async () => {
      const controls = {...this.controls, ...patch};
      await this.request({type: 'setAudioControls', ...controls});
      this.controls = controls;
    });
    this.controlQueue = update.catch(() => undefined);
    await update;
  }

  async close(): Promise<void> {
    await this.startPromise?.catch(() => undefined);
    const child = this.child;
    if (!child) return;
    this.closing = true;
    try {
      await this.write(child, {type: 'close'});
    } finally {
      if (this.child === child) {
        this.child = null;
        child.kill();
      }
      this.closing = false;
    }
  }

  private async request(message: Record<string, unknown>): Promise<Response> {
    if (!this.child) {
      this.startPromise ??= this.spawnChild().finally(() => {
        this.startPromise = null;
      });
      await this.startPromise;
    }
    return this.write(this.child, message);
  }

  private async spawnChild(): Promise<void> {
    const child = spawn(this.binaryPath ?? findAudioEngineBinary(), [], {
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    this.child = child;
    this.pending = Buffer.alloc(0);
    child.stdin!.on('error', () => undefined);
    child.stdout!.on('data', (chunk: Buffer) => this.handleStdout(child, chunk));
    child.stderr!.on('data', (chunk: Buffer) => {
      const detail = chunk.toString('utf8').trim();
      if (detail) this.log(`[livecode:audio] sidecar stderr: ${detail}`);
    });
    child.once('error', error => {
      this.handleChildExit(child, new Error(`Could not start audio engine: ${error.message}`));
    });
    child.once('close', (code, signal) => {
      const reason = signal ? `signal ${signal}` : `code ${code ?? 'unknown'}`;
      this.handleChildExit(child, new Error(`Audio engine exited with ${reason}`));
    });
    await this.write(child, {type: 'hello', protocol: PROTOCOL_VERSION});
  }

  private write(child: ChildProcess | null, message: Record<string, unknown>): Promise<Response> {
    if (!child?.stdin || this.child !== child) {
      return Promise.reject(new Error('Audio engine is not running'));
    }
    const id = this.requestId++;
    return new Promise((resolve, reject) => {
      this.callbacks.set(id, {resolve, reject});
      const body = Buffer.from(JSON.stringify({...message, id}));
      const header = Buffer.alloc(4);
      header.writeUInt32BE(body.length);
      child.stdin!.write(Buffer.concat([header, body]), error => {
        if (error && this.callbacks.delete(id)) {
          reject(new Error(`Could not write to audio engine: ${error.message}`));
        }
      });
    });
  }

  private handleStdout(child: ChildProcess, chunk: Buffer): void {
    if (this.child !== child) return;
    this.pending = Buffer.concat([this.pending, chunk]);
    try {
      while (this.pending.length >= 4 && this.pending.length >= 4 + this.pending.readUInt32BE(0)) {
        const length = this.pending.readUInt32BE(0);
        const frame = JSON.parse(this.pending.subarray(4, 4 + length).toString('utf8')) as Frame;
        this.pending = this.pending.subarray(4 + length);
        this.handleFrame(frame);
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      this.handleChildExit(child, new Error(`Audio engine returned invalid IPC: ${detail}`));
      child.kill();
    }
  }

  private handleFrame(frame: Frame): void {
    if (frame.id !== undefined) {
      const callback = this.callbacks.get(frame.id);
      this.callbacks.delete(frame.id);
      if (frame.error) callback?.reject(new Error(frame.error));
      else callback?.resolve(frame);
      return;
    }
    if (!('type' in frame)) return;
    if (frame.type === 'audio.aecStats') {
      this.log(`[livecode:audio] ${JSON.stringify(frame)}`);
      for (const listener of this.aecStatsListeners) listener(frame as unknown as AecStats);
      return;
    }
    if (frame.type === 'transportState' && typeof frame.state === 'string') {
      this.emitTransport({type: 'state', state: frame.state});
    } else if (frame.type === 'transportData') {
      this.emitTransport({type: 'data', message: frame.message});
    } else if (frame.type === 'transportError' && typeof frame.message === 'string') {
      this.emitTransport({type: 'error', message: frame.message});
    } else if (frame.type === 'playback' && typeof frame.at === 'number') {
      const event: PlaybackEvent =
        frame.state === 'started'
          ? {state: 'started', at: frame.at}
          : {state: 'ended', at: frame.at, truncated: frame.truncated === true};
      for (const listener of this.playbackListeners) listener(event);
    }
  }

  private handleChildExit(child: ChildProcess, error: Error): void {
    if (this.child !== child) return;
    this.child = null;
    this.pending = Buffer.alloc(0);
    if (!this.closing) {
      this.log(`[livecode:audio] ${error.message}`);
      this.emitTransport({type: 'state', state: 'closed'});
    }
    for (const callback of this.callbacks.values()) callback.reject(error);
    this.callbacks.clear();
  }

  private emitTransport(event: AudioTransportEvent): void {
    for (const listener of this.transportListeners) listener(event);
  }
}

/**
 * Playout rate assumed when a frontend does not name one. Both the OpenAI
 * Realtime and the DashScope Audio APIs return 24 kHz mono PCM.
 */
const DEFAULT_OUTPUT_SAMPLE_RATE = 24_000;

/**
 * Capture rate for the raw PCM transports, in Hz. The engine resamples from the
 * device rate, so the value only has to match what the frontend expects.
 */
function inputSampleRate(mode: AudioTransportMode): number {
  return mode === 'qwen-websocket' || mode === 'duplex-websocket' ? 16_000 : 24_000;
}

/** Encodes a recorded track (s16le mono, 48 kHz) as 16 kHz mono 16-bit FLAC. */
export async function encodeFlac(
  pcmPath: string,
  flacPath: string,
  binaryPath = findAudioEngineBinary()
): Promise<void> {
  await promisify(execFile)(binaryPath, ['encode-flac', pcmPath, flacPath]);
}

/** Resolves the prebuilt binary from the platform package installed as an optional dependency. */
export function findAudioEngineBinary(): string {
  if (process.env.LIVECODE_AUDIO_BINARY) return process.env.LIVECODE_AUDIO_BINARY;
  const packageName = `@amphionteam/livecode-voice-${process.platform}-${process.arch}`;
  try {
    const {binary} = require(`${packageName}/package.json`) as {
      binary: string;
    };
    return require.resolve(`${packageName}/${binary}`);
  } catch {
    throw new Error(
      `Could not find the audio engine binary for ${process.platform}-${process.arch}. Reinstall the LiveCode package so npm adds ${packageName}; in a LiveCode checkout, run pnpm audio:package.`
    );
  }
}
