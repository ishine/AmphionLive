import type {
  AudioEngine,
  AudioTransportEvent,
  Delivery,
  Disposable,
  FrontendNotice,
  FrontendProtocol,
  RealtimeEvent,
  SessionOptions,
} from '@amphionlive/core';
import {WebSocket as UndiciWebSocket} from 'undici';
import {DELEGATE_KINDS, MEMORY_OPS, type DelegateKind, type MemoryOp} from './flexislm-contract.js';
import {delegationText, routeKindless} from './delegation-route.js';
import {FlexiSlmRuntime, INPUT_SAMPLE_RATE} from './flexislm-runtime.js';
import {jevDeciderFromEnv} from './jev-decider.js';
import {attributeNotice, emptyLedger, noteDelegation, previousLine, type Ledger} from './task-ledger.js';
import type {
  FrontendMetadata,
  FrontendSetup,
  RealtimeApiOptions,
  RealtimeFrontend,
} from '@amphionlive/provider-realtime';

/**
 * Q&A: the plain voice-assistant prompt, no tools, nothing but the microphone.
 * Delegation: the trained delegation prompt, tools, saved memories and event wording.
 * The server builds the prompt for either mode from the contract it trained on.
 */
export type FlexiSlmMode = 'qa' | 'delegation';

const METADATA: Record<FlexiSlmMode, FrontendMetadata> = {
  delegation: {
    name: 'amphionlive-1',
    summary: 'FlexiSLM duplex (80 ms frames) that hands coding work to the agent',
    implemented: true,
  },
  qa: {
    name: 'amphionlive-1-qa',
    summary: 'FlexiSLM duplex (80 ms frames) as a plain voice assistant, no tools',
    implemented: true,
  },
};

/** dots speaks at 48 kHz; the engine resamples to the device. */
const OUTPUT_SAMPLE_RATE = 48_000;
const MAX_GREETING_BASE64_LENGTH = (4 * OUTPUT_SAMPLE_RATE * 2 * 4) / 3;
/** Loading the prompt takes well under a second; a cold server can take longer. */
const READY_TIMEOUT_MS = 60_000;
/** One model frame of silence: the clock runs on microphone audio, so a closed mic still sends it. */
const FRAME_MS = 80;
const SILENT_FRAME = Buffer.alloc((INPUT_SAMPLE_RATE * 2 * FRAME_MS) / 1000);
/** A delegation that repeats the last one's text within this window is the model echoing itself. */
const REPEAT_DELEGATION_MS = 30_000;
/** The header typed text carries (`userTextMessage`), when the model writes it where `[paste #n]` belongs. */
const USER_TEXT_REF = /\[USER TEXT #(\d+)\]/g;

/** The parts of a WebSocket this frontend uses; tests pass a fake. */
export interface FrameSocket {
  binaryType?: string;
  send(data: string | Uint8Array): void;
  close(): void;
  addEventListener(
    type: 'open' | 'message' | 'close' | 'error',
    listener: (event: {data?: unknown}) => void
  ): void;
}

export type FrameSocketFactory = (url: string, headers: Record<string, string>) => FrameSocket;

/** Client → server JSON frames; microphone audio goes as binary PCM16 16 kHz frames. */
export type FlexiSlmClientFrame =
  | {
      type: 'session.start';
      mode: FlexiSlmMode;
      memories: string[];
      /** A reference voice the server knows by name (`frontend.voice`); others get its default. */
      voice: string;
      greeting?: boolean;
      prompt_language?: 'en' | 'zh';
    }
  /** Read by the model before its next frame: typed text as `user`, backend events as `tool`. */
  | {type: 'input.text'; role: 'user' | 'tool'; text: string}
  | {type: 'session.end'};

/** Server → client JSON frames; the model's speech comes as binary PCM16 48 kHz frames. */
export type FlexiSlmServerFrame =
  | {
      type: 'session.ready';
      mode: FlexiSlmMode;
      output_sample_rate: number;
      prompt_language?: 'en' | 'zh';
    }
  | {type: 'session.greeting'; sample_rate: number; audio: string}
  | {type: 'reply.started'; frame: number}
  | {type: 'reply.text'; frame: number; delta: string}
  | {type: 'reply.done'; frame: number; reason: string; text: string}
  /** The user cut in and the model stopped talking. */
  | {type: 'yield'; frame: number; prob: number}
  | {
      type: 'tool_call';
      frame: number;
      text: string;
      name: string | null;
      arguments: Record<string, string>;
    }
  | {
      type: 'stats';
      frame: number;
      backlog_frames: number;
      /** How long the newest microphone audio waited before its frames ran. */
      input_lag_ms?: number;
      frame_ms_p50: number;
      frame_ms_max: number;
    }
  | {type: 'input.read'; role: string; frame: number}
  | {type: 'user.text'; delta?: string; final?: boolean; text?: string}
  | {type: 'error'; message: string};

/**
 * The FlexiSLM duplex model served frame by frame (Duplex `duplex_flexislm.serve.server`).
 *
 * Microphone audio from the engine's raw duplex transport (16 kHz, echo-cancelled) goes to the
 * server as it is captured; the server runs one model step per 80 ms of it and streams back
 * speech patch by patch with the reply's text, yields and tool calls. In delegation mode
 * {@link FlexiSlmRuntime} words notices in the trained event format and decides when they may go.
 */
export class FlexiSlmDuplexFrontend implements RealtimeFrontend {
  readonly frontend: FrontendMetadata;
  readonly protocol: FrontendProtocol;

  private readonly listeners = new Set<(event: RealtimeEvent) => void>();
  private readonly runtime: FlexiSlmRuntime;
  private readonly log: (message: string) => void;
  private socket: FrameSocket | undefined;
  private audio: AudioEngine | undefined;
  private subscription: Disposable | undefined;
  private silence: NodeJS.Timeout | undefined;
  private speakerSuppressed = false;
  private speech = '';
  private calls = 0;
  private lastDelegation: {text: string; at: number} | undefined;
  private lastMemoryCall: {key: string; at: number} | undefined;
  /** Which request the one open slot is, and the requests it replaced. */
  private ledger: Ledger = emptyLedger();
  private kindless: Promise<void> = Promise.resolve();
  private readonly decider = jevDeciderFromEnv();
  /** Final captions since the last delegation, in arrival order. */
  private heard: string[] = [];
  private ready = false;
  private greetingReceived = false;
  private closed = false;

  constructor(
    private readonly options: RealtimeApiOptions,
    private readonly mode: FlexiSlmMode,
    private readonly openSocket: FrameSocketFactory = (url, headers) =>
      new UndiciWebSocket(url, {headers}) as unknown as FrameSocket,
    log?: (message: string) => void
  ) {
    this.frontend = METADATA[mode];
    const delegation = mode === 'delegation';
    this.protocol = {
      voiceApproval: false,
      repairsCorrections: false,
      userInput: delegation,
      memory: delegation,
    };
    this.log = log ?? (() => undefined);
    this.runtime = new FlexiSlmRuntime({log: this.log});
  }

  configure(): FrontendSetup {
    return {
      transportMode: 'duplex-websocket',
      inputSampleRate: INPUT_SAMPLE_RATE,
      outputSampleRate: this.options.outputSampleRate ?? OUTPUT_SAMPLE_RATE,
    };
  }

  async connect(session: SessionOptions, audio: AudioEngine): Promise<void> {
    const url = this.options.websocketUrl;
    if (!url) throw new Error(`${this.frontend.name} needs frontend.websocketUrl`);
    this.audio = audio;
    const headers: Record<string, string> = this.options.apiKey
      ? {authorization: `Bearer ${this.options.apiKey}`}
      : {};
    const socket = this.openSocket(url, headers);
    socket.binaryType = 'arraybuffer';
    this.socket = socket;
    const ready = new Promise<void>((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error('FlexiSLM server did not get ready in time')),
        READY_TIMEOUT_MS
      );
      timer.unref();
      socket.addEventListener('open', () => {
        this.send({
          type: 'session.start',
          mode: this.mode,
          memories: this.mode === 'delegation' ? [...(session.savedMemories ?? [])] : [],
          voice: session.voice,
          greeting: true,
          ...(this.options.promptLanguage ? {prompt_language: this.options.promptLanguage} : {}),
        });
      });
      socket.addEventListener('message', event => {
        if (typeof event.data !== 'string') {
          this.play(event.data);
          return;
        }
        const frame = parseFrame(event.data);
        if (frame?.type === 'session.ready' && !this.ready) {
          clearTimeout(timer);
          if (
            this.options.promptLanguage &&
            frame.prompt_language !== this.options.promptLanguage
          ) {
            reject(new Error('AmphionLive did not confirm the requested system prompt language'));
            socket.close();
            return;
          }
          this.ready = true;
          resolve();
          return;
        }
        if (frame?.type === 'error' && !this.ready) {
          clearTimeout(timer);
          reject(new Error(`FlexiSLM server refused the session: ${frame.message}`));
          return;
        }
        if (frame) this.handleFrame(frame);
      });
      socket.addEventListener('close', () => {
        clearTimeout(timer);
        if (!this.ready) reject(new Error('FlexiSLM server closed the connection'));
        else this.end('FlexiSLM server closed the connection');
      });
      socket.addEventListener('error', () => {
        if (this.ready) this.emit({type: 'error', message: 'FlexiSLM connection error'});
      });
    });
    try {
      await ready;
    } catch (error) {
      this.socket = undefined;
      socket.close();
      throw error;
    }
    this.subscription = audio.onTransportEvent(event => this.handleTransport(event));
    this.emit({type: 'session.started'});
  }

  onEvent(listener: (event: RealtimeEvent) => void): Disposable {
    this.listeners.add(listener);
    return {dispose: () => this.listeners.delete(listener)};
  }

  /** Q&A mode trained on the microphone alone: every notice stays out. */
  deliver(notice: FrontendNotice): Delivery {
    if (notice.type === 'result' || notice.type === 'replied') {
      const attributed = attributeNotice(this.ledger, notice);
      if (!attributed || this.mode === 'qa') return {spoken: false, context: []};
      return this.runtime.deliver(attributed);
    }
    if (this.mode === 'qa') return {spoken: false, context: []};
    return this.runtime.deliver(notice);
  }

  /** The model's clock is the microphone, so a closed microphone sends silence instead. */
  setInputPaused(paused: boolean): void {
    clearInterval(this.silence);
    this.silence = undefined;
    if (!paused) return;
    this.silence = setInterval(() => this.sendAudio(SILENT_FRAME), FRAME_MS);
    this.silence.unref();
  }

  async close(): Promise<void> {
    this.closed = true;
    clearInterval(this.silence);
    this.silence = undefined;
    this.subscription?.dispose();
    this.subscription = undefined;
    if (this.socket) this.send({type: 'session.end'});
    this.socket?.close();
    this.socket = undefined;
  }

  private handleTransport(event: AudioTransportEvent): void {
    if (event.type === 'error') {
      this.emit({type: 'error', message: event.message});
      return;
    }
    if (event.type !== 'data' || this.silence) return;
    const message = event.message as {type?: unknown; audio?: unknown} | undefined;
    if (message?.type !== 'audio.input' || typeof message.audio !== 'string') return;
    this.sendAudio(Buffer.from(message.audio, 'base64'));
  }

  /**
   * Audio goes out as captured. The runtime still packs it in one-second units: those carry the
   * typed text and backend events it lets through, which the model reads before its next frame.
   */
  private sendAudio(pcm: Buffer): void {
    if (this.mode === 'delegation') {
      for (const unit of this.runtime.addAudio(pcm)) {
        for (const text of unit.userText) this.send({type: 'input.text', role: 'user', text});
        for (const text of unit.events) this.send({type: 'input.text', role: 'tool', text});
      }
    }
    this.socket?.send(pcm);
  }

  private play(data: unknown): void {
    if (this.speakerSuppressed) return;
    const bytes =
      data instanceof ArrayBuffer
        ? Buffer.from(data)
        : ArrayBuffer.isView(data)
          ? Buffer.from(data.buffer, data.byteOffset, data.byteLength)
          : undefined;
    if (bytes?.length) this.audio?.sendData({type: 'audio.play', audio: bytes.toString('base64')});
  }

  private handleFrame(frame: FlexiSlmServerFrame): void {
    switch (frame.type) {
      case 'session.greeting':
        if (
          this.ready &&
          !this.closed &&
          !this.greetingReceived &&
          frame.sample_rate === OUTPUT_SAMPLE_RATE &&
          typeof frame.audio === 'string' &&
          frame.audio.length > 0 &&
          frame.audio.length <= MAX_GREETING_BASE64_LENGTH
        ) {
          this.greetingReceived = true;
          this.audio?.sendData({type: 'audio.play', audio: frame.audio, greeting: true});
        }
        break;
      case 'reply.started':
        this.endSpeech();
        this.suppressSpeaker(false);
        break;
      case 'reply.text':
        this.speech += frame.delta;
        this.emit({type: 'output_transcript.added', transcript: frame.delta});
        break;
      case 'reply.done':
        this.endSpeech();
        break;
      case 'yield':
        // The rest of the cut-off line must not play.
        this.suppressSpeaker(true);
        break;
      case 'tool_call':
        this.toolCall(frame);
        break;
      case 'stats':
        if (frame.backlog_frames > 2 || (frame.input_lag_ms ?? 0) > 300)
          this.log(
            `FlexiSLM behind: ${frame.backlog_frames} frames, input lag ${frame.input_lag_ms ?? '?'} ms ` +
              `(frame p50 ${frame.frame_ms_p50} ms)`
          );
        break;
      case 'user.text':
        if (frame.final && frame.text?.trim()) this.heard.push(frame.text.trim());
        break;
      case 'error':
        this.emit({type: 'error', message: frame.message});
        break;
    }
  }

  private toolCall(frame: Extract<FlexiSlmServerFrame, {type: 'tool_call'}>): void {
    const args = frame.arguments ?? {};
    // Typed text reaches the model as `[USER TEXT #n]`, and a delegation refers to it as `[paste #n]`,
    // which the core expands into what was typed. The model sometimes copies the input header
    // instead; read it as the reference it means, so the agent still gets the typed words.
    const text = (args.text ?? '').trim().replace(USER_TEXT_REF, '[paste #$1]');
    if (this.mode !== 'delegation' || !text) {
      this.log(`frame ${frame.frame}: unusable tool call ${frame.text}`);
      return;
    }
    if (frame.name === 'delegate' && DELEGATE_KINDS.includes(args.kind as DelegateKind)) {
      this.acceptDelegation(frame.frame, text, args.kind as DelegateKind);
    } else if (frame.name === 'delegate') {
      // checkpoint-6000 writes delegate with text and no kind. Dropping it
      // leaves the agent with nothing. The kind it did not say is decided here;
      // an explicit kind above is not reconsidered.
      this.kindless = this.kindless
        .then(() => this.acceptKindless(frame.frame, text))
        .catch(() => this.log(`frame ${frame.frame}: kindless delegation was not routed`));
    } else if (frame.name === 'memory' && MEMORY_OPS.includes(args.op as MemoryOp)) {
      // Repeated on the next frames like a delegation: a second remove would report a miss.
      const now = Date.now();
      const key = `${args.op} ${text.toLowerCase()}`;
      if (this.lastMemoryCall?.key === key && now - this.lastMemoryCall.at < REPEAT_DELEGATION_MS) {
        this.log(`frame ${frame.frame}: dropped a repeated memory ${args.op} of "${text}"`);
        return;
      }
      this.lastMemoryCall = {key, at: now};
      this.emit({type: 'memory.requested', op: args.op as MemoryOp, text});
    } else {
      this.log(`frame ${frame.frame}: unusable tool call ${frame.text}`);
    }
  }

  /** An explicit kind. A repeat of the same text inside the window is not sent again. */
  private acceptDelegation(frame: number | undefined, text: string, kind: DelegateKind): void {
    const now = Date.now();
    const same = this.lastDelegation?.text.toLowerCase() === text.toLowerCase();
    // A second copy while this request is still open is the model repeating itself.
    // Once that request has finished, the same words are a new request.
    const stillOpen = this.ledger.current?.instructions.some(item => item.toLowerCase() === text.toLowerCase());
    if (same && stillOpen && now - (this.lastDelegation?.at ?? 0) < REPEAT_DELEGATION_MS) {
      this.log(`frame ${frame}: dropped a repeated delegation (${kind}) of "${text}"`);
      return;
    }
    const delegationId = `flexislm-${this.calls + 1}`;
    noteDelegation(this.ledger, kind, text, delegationId);
    this.heard = [];
    this.lastDelegation = {text, at: now};
    this.calls += 1;
    this.emit({
      type: 'delegation.created',
      delegationId,
      text,
      mode: kind,
    });
  }

  /**
   * No kind. An exact repeat is dropped. Anything else is JEV's decision when
   * that transport is configured, and the rules' when it is not.
   * `steer` is sent as `task`: with a task already open the orchestrator steers,
   * and with none it opens one.
   */
  private async acceptKindless(frame: number | undefined, text: string): Promise<void> {
    const spoken = delegationText(text, this.heard);
    const route = await routeKindless(
      spoken,
      this.ledger.current?.instructions ?? [],
      this.decider,
      previousLine(this.ledger)
    );
    text = spoken;
    if (route === 'drop') {
      this.heard = [];
      this.log(`frame ${frame}: dropped a repeated or empty delegation of "${text}"`);
      return;
    }
    const kind: DelegateKind = route === 'cancel' ? 'cancel' : route === 'interrupt' ? 'interrupt' : 'task';
    this.acceptDelegation(frame, text, kind);
  }

  /** Only what was said reaches the transcript; a reply cut by a yield keeps what came before. */
  private endSpeech(): void {
    if (!this.speech) return;
    this.emit({type: 'turn.done', role: 'assistant', transcript: this.speech});
    this.speech = '';
  }

  private suppressSpeaker(suppressed: boolean): void {
    if (this.speakerSuppressed === suppressed) return;
    this.speakerSuppressed = suppressed;
    void this.audio?.setSpeakerSuppressed(suppressed).catch(() => undefined);
  }

  private send(frame: FlexiSlmClientFrame): void {
    this.socket?.send(JSON.stringify(frame));
  }

  private end(reason: string): void {
    if (this.closed) return;
    this.closed = true;
    this.emit({type: 'closed', reason});
  }

  private emit(event: RealtimeEvent): void {
    for (const listener of this.listeners) listener(event);
  }
}

function parseFrame(data: string): FlexiSlmServerFrame | undefined {
  try {
    const frame = JSON.parse(data) as {type?: unknown};
    return typeof frame?.type === 'string' ? (frame as FlexiSlmServerFrame) : undefined;
  } catch {
    return undefined;
  }
}
