import {afterEach, describe, expect, it, vi} from 'vitest';
import {SidecarAudioEngine, findAudioEngineBinary} from '../harness/audio-io/src/index.js';

const missingBinary = '/livecode-tests/audio-engine-does-not-exist';

describe('SidecarAudioEngine', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it('rejects pending startup requests without writing to stderr', async () => {
    const stderr = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const log = vi.fn<(message: string) => void>();
    const audio = new SidecarAudioEngine(missingBinary, log);

    await expect(audio.listDevices('input')).rejects.toThrow(/audio engine/i);
    await expect(audio.close()).resolves.toBeUndefined();
    expect(stderr).not.toHaveBeenCalled();
    expect(log).toHaveBeenCalledWith(expect.stringContaining('Could not start'));
  });

  it.each(['microphone', 'speaker'] as const)(
    'preserves both controls when %s updates first during concurrent requests',
    async first => {
      const audio = new SidecarAudioEngine();
      let release!: (value: object) => void;
      const request = vi
        .fn()
        .mockResolvedValue({})
        .mockImplementationOnce(
          () =>
            new Promise<object>(resolve => {
              release = resolve;
            })
        );
      Object.defineProperty(audio, 'request', {value: request});
      const pending =
        first === 'microphone' ? audio.setMicrophoneMuted(true) : audio.setSpeakerSuppressed(true);
      await Promise.resolve();
      const concurrent =
        first === 'microphone' ? audio.setSpeakerSuppressed(true) : audio.setMicrophoneMuted(true);
      await Promise.resolve();
      expect(request).toHaveBeenCalledTimes(1);
      release({});
      await Promise.all([pending, concurrent]);
      expect(request).toHaveBeenLastCalledWith({
        type: 'setAudioControls',
        microphoneMuted: true,
        speakerSuppressed: true,
      });
      await audio.setMicrophoneMuted(false);
      expect(request).toHaveBeenLastCalledWith({
        type: 'setAudioControls',
        microphoneMuted: false,
        speakerSuppressed: true,
      });
      await audio.setSpeakerSuppressed(false);
      expect(request).toHaveBeenLastCalledWith({
        type: 'setAudioControls',
        microphoneMuted: false,
        speakerSuppressed: false,
      });
    }
  );

  it('continues queued controls after a failure without committing the failed update', async () => {
    const audio = new SidecarAudioEngine();
    const request = vi
      .fn()
      .mockRejectedValueOnce(new Error('control failed'))
      .mockResolvedValue({});
    Object.defineProperty(audio, 'request', {value: request});
    const failed = audio.setMicrophoneMuted(true);
    const next = audio.setSpeakerSuppressed(true);
    await expect(failed).rejects.toThrow('control failed');
    await next;
    expect(request).toHaveBeenLastCalledWith({
      type: 'setAudioControls',
      microphoneMuted: false,
      speakerSuppressed: true,
    });
  });
  it('passes recording through the Duplex raw transport and uses its recording clock', async () => {
    const audio = new SidecarAudioEngine();
    const request = vi.fn().mockResolvedValue({clockEpochMs: 1234});
    Object.defineProperty(audio, 'request', {value: request});
    audio.setTransportMode('duplex-websocket', 24000);
    await audio.openDevices({recordDir: '/tmp/session'});
    expect(request).toHaveBeenCalledWith({
      type: 'openRawDevices',
      inputSampleRate: 16000,
      outputSampleRate: 24000,
      recordDir: '/tmp/session',
    });
    expect(audio.recordingEpochMs).toBe(1234);
  });

  it('routes AEC telemetry separately from provider data and permits unsubscribe', () => {
    const log = vi.fn();
    const audio = new SidecarAudioEngine(undefined, log);
    const listener = vi.fn();
    const transport = vi.fn();
    const subscription = audio.onAecStats(listener);
    audio.onTransportEvent(transport);
    const event = {type: 'audio.aecStats', at: 1, enabled: true, delayHintMs: 50, delayMs: null};
    const dispatch = (audio as unknown as {handleFrame(frame: unknown): void}).handleFrame.bind(
      audio
    );
    dispatch(event);
    expect(listener).toHaveBeenCalledWith(event);
    expect(transport).not.toHaveBeenCalled();
    expect(log).toHaveBeenCalledWith(expect.stringContaining('audio.aecStats'));
    subscription.dispose();
    dispatch(event);
    expect(listener).toHaveBeenCalledTimes(1);
  });

  it('supports testing an explicit build without replacing the installed binary', () => {
    vi.stubEnv('LIVECODE_AUDIO_BINARY', '/tmp/livecode-voice-aec');
    expect(findAudioEngineBinary()).toBe('/tmp/livecode-voice-aec');
  });
});
