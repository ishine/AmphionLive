use std::str::FromStr;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, FromSample, Sample, SampleFormat, SizedSample, SupportedBufferSize};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use serde::Serialize;

use crate::audio::{AudioHealth, AudioShared};

const DEVICE_BUFFER_MILLIS: usize = 200;
const INPUT_CALLBACK_MILLIS: u32 = 10;
// PulseAudio's playback target is two callback periods. Two 10 ms periods
// underrun constantly on WSLg and other forwarded sinks, which turns speech
// into crackles; 2 x 30 ms is still short enough for prompt barge-in.
const OUTPUT_CALLBACK_MILLIS: u32 = 30;
const PLAYOUT_QUEUE_MILLIS: usize = 500;
// Silence queued ahead of audio whenever the playout queue has run dry, so
// network jitter is absorbed instead of punching gaps into speech.
const PLAYOUT_PRIME_MILLIS: usize = 60;
// Played audio copied out for recording, waiting for the capture worker.
const PLAYED_TAP_MILLIS: usize = 1_000;

fn realtime_buffer_size(
    sample_rate: u32,
    callback_millis: u32,
    supported: &SupportedBufferSize,
) -> BufferSize {
    match *supported {
        SupportedBufferSize::Range { min, max } => BufferSize::Fixed(
            (sample_rate * callback_millis / 1_000)
                .max(1)
                .clamp(min, max),
        ),
        SupportedBufferSize::Unknown => BufferSize::Default,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceKind {
    Input,
    Output,
}

impl DeviceKind {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "input" => Ok(Self::Input),
            "output" => Ok(Self::Output),
            _ => bail!("unsupported device kind: {value}"),
        }
    }
}

#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct AudioDevice {
    pub id: String,
    pub name: String,
}

/// An active input stream and the mono f32 samples produced by its callback.
pub struct OpenInput {
    _stream: Option<cpal::Stream>,
    pub sample_rate: u32,
    samples: Option<HeapCons<f32>>,
}

impl OpenInput {
    /// Input fed by the virtual clock instead of a device callback.
    pub fn from_samples(sample_rate: u32, samples: HeapCons<f32>) -> Self {
        Self {
            _stream: None,
            sample_rate,
            samples: Some(samples),
        }
    }

    pub fn take_samples(&mut self) -> HeapCons<f32> {
        self.samples
            .take()
            .expect("input samples can only be consumed by one capture worker")
    }
}

/// An active output stream and the bounded queue consumed by its callback.
pub struct OpenOutput {
    _stream: Option<cpal::Stream>,
    pub sample_rate: u32,
    pub channels: usize,
    sink: Option<OutputSink>,
    tap: Option<HeapCons<f32>>,
    reference: Option<HeapCons<f32>>,
}

impl OpenOutput {
    /// Output drained by the virtual clock instead of a device callback.
    pub fn from_sink(sample_rate: u32, channels: usize, sink: OutputSink) -> Self {
        Self {
            _stream: None,
            sample_rate,
            channels,
            sink: Some(sink),
            tap: None,
            reference: None,
        }
    }

    /// What the device actually played (first channel), when opened for recording.
    pub fn take_tap(&mut self) -> Option<HeapCons<f32>> {
        self.tap.take()
    }

    pub fn take_reference(&mut self) -> Option<HeapCons<f32>> {
        self.reference.take()
    }

    pub fn take_sink(&mut self) -> OutputSink {
        self.sink
            .take()
            .expect("output sink can only be consumed by one playout worker")
    }
}

/// Creates the playout queue: the decoder pushes into the sink, the device
/// callback drains the source. The queue is lock-free so the callback never
/// waits on, or loses a period to, the decoder thread.
pub(crate) fn playout_queue(sample_rate: u32, channels: usize) -> (OutputSink, OutputSource) {
    let frames = |millis: usize| sample_rate as usize * millis / 1_000;
    let (producer, consumer) = HeapRb::new(frames(PLAYOUT_QUEUE_MILLIS) * channels).split();
    (
        OutputSink {
            producer,
            channels,
            sample_rate,
            prime_samples: frames(PLAYOUT_PRIME_MILLIS) * channels,
        },
        OutputSource { consumer },
    )
}

/// The decoder side of the playout queue.
pub struct OutputSink {
    producer: HeapProd<f32>,
    channels: usize,
    sample_rate: u32,
    prime_samples: usize,
}

impl OutputSink {
    pub fn push_interleaved(&mut self, samples: &[f32]) {
        debug_assert_eq!(samples.len() % self.channels, 0);
        if self.producer.is_empty() {
            self.producer
                .push_iter(std::iter::repeat_n(0.0, self.prime_samples));
        }
        // Whole frames only, so a full queue never shifts channel alignment.
        let room = self.producer.vacant_len() / self.channels * self.channels;
        self.producer
            .push_slice(&samples[..samples.len().min(room)]);
    }

    /// How long audio pushed now waits in the queue: what is queued, or the
    /// silence a dry queue is primed with.
    pub fn wait(&self) -> Duration {
        let samples = if self.producer.is_empty() {
            self.prime_samples
        } else {
            self.producer.occupied_len()
        };
        Duration::from_secs_f64(samples as f64 / self.channels as f64 / f64::from(self.sample_rate))
    }

    /// Frames waiting for the device, so a producer can pace itself instead of overflowing.
    pub fn delay_ms(&self) -> f64 {
        let samples = self.producer.occupied_len()
            + if self.producer.is_empty() {
                self.prime_samples
            } else {
                0
            };
        samples as f64 * 1000.0 / (self.channels as f64 * self.sample_rate as f64)
    }

    pub fn queued_frames(&self) -> usize {
        self.producer.occupied_len() / self.channels
    }
}

/// The device-callback side of the playout queue.
pub struct OutputSource {
    consumer: HeapCons<f32>,
}

impl OutputSource {
    /// Fills one device period; suppressed audio is drained but not played.
    pub fn fill(&mut self, output: &mut [f32], suppressed: bool) {
        let read = self.consumer.pop_slice(output);
        output[read..].fill(0.0);
        if suppressed {
            output.fill(0.0);
        }
    }
}

pub fn list_devices(kind: DeviceKind) -> Result<Vec<AudioDevice>> {
    let host = cpal::default_host();
    let devices: Box<dyn Iterator<Item = cpal::Device>> = match kind {
        DeviceKind::Input => Box::new(
            host.input_devices()
                .context("could not enumerate input devices")?,
        ),
        DeviceKind::Output => Box::new(
            host.output_devices()
                .context("could not enumerate output devices")?,
        ),
    };

    devices
        .map(|device| {
            let id = device
                .id()
                .context("could not read audio device id")?
                .to_string();
            let name = device
                .description()
                .context("could not read audio device description")?
                .name()
                .to_owned();
            Ok(AudioDevice { id, name })
        })
        .collect()
}

pub fn open_input(
    device_id: Option<&str>,
    shared: AudioShared,
    health: AudioHealth,
) -> Result<OpenInput> {
    let device = resolve_device(DeviceKind::Input, device_id)?;
    let supported = device
        .default_input_config()
        .context("could not read the input device's default config")?;
    let sample_rate = supported.sample_rate();
    let channels = usize::from(supported.channels());
    let capacity = sample_rate as usize * DEVICE_BUFFER_MILLIS / 1_000;
    let (producer, samples) = HeapRb::new(capacity).split();
    let mut config = supported.config();
    // PulseAudio's default can batch seconds of audio, overflowing our bounded
    // capture queue and sending only fragments of speech. Request 10 ms callbacks.
    config.buffer_size =
        realtime_buffer_size(sample_rate, INPUT_CALLBACK_MILLIS, supported.buffer_size());

    let stream = match supported.sample_format() {
        SampleFormat::I8 => {
            build_input_stream::<i8>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::I16 => {
            build_input_stream::<i16>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::I24 => {
            build_input_stream::<cpal::I24>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::I32 => {
            build_input_stream::<i32>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::I64 => {
            build_input_stream::<i64>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::U8 => {
            build_input_stream::<u8>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::U16 => {
            build_input_stream::<u16>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::U24 => {
            build_input_stream::<cpal::U24>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::U32 => {
            build_input_stream::<u32>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::U64 => {
            build_input_stream::<u64>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::F32 => {
            build_input_stream::<f32>(&device, &config, channels, producer, shared, health)
        }
        SampleFormat::F64 => {
            build_input_stream::<f64>(&device, &config, channels, producer, shared, health)
        }
        format => bail!("unsupported input sample format: {format}"),
    }?;
    stream.play().context("could not start input stream")?;

    Ok(OpenInput {
        _stream: Some(stream),
        sample_rate,
        samples: Some(samples),
    })
}

pub fn open_output(
    device_id: Option<&str>,
    shared: AudioShared,
    health: AudioHealth,
    record: bool,
) -> Result<OpenOutput> {
    let device = resolve_device(DeviceKind::Output, device_id)?;
    let supported = device
        .default_output_config()
        .context("could not read the output device's default config")?;
    let sample_rate = supported.sample_rate();
    let channels = usize::from(supported.channels());
    let (sink, source) = playout_queue(sample_rate, channels);
    let (tap, recorded) = if record {
        let (producer, consumer) =
            HeapRb::new(sample_rate as usize * PLAYED_TAP_MILLIS / 1_000).split();
        (Some(producer), Some(consumer))
    } else {
        (None, None)
    };
    let (reference_tx, reference_rx) = if shared.settings.reference == "callback" {
        let (tx, rx) = HeapRb::new(sample_rate as usize).split();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let callback_sink = TappedSource {
        source,
        tap,
        reference: reference_tx,
        channels,
    };
    let mut config = supported.config();
    config.buffer_size =
        realtime_buffer_size(sample_rate, OUTPUT_CALLBACK_MILLIS, supported.buffer_size());

    let stream = match supported.sample_format() {
        SampleFormat::I8 => {
            build_output_stream::<i8>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::I16 => {
            build_output_stream::<i16>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::I24 => {
            build_output_stream::<cpal::I24>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::I32 => {
            build_output_stream::<i32>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::I64 => {
            build_output_stream::<i64>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::U8 => {
            build_output_stream::<u8>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::U16 => {
            build_output_stream::<u16>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::U24 => {
            build_output_stream::<cpal::U24>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::U32 => {
            build_output_stream::<u32>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::U64 => {
            build_output_stream::<u64>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::F32 => {
            build_output_stream::<f32>(&device, &config, callback_sink, shared, health)
        }
        SampleFormat::F64 => {
            build_output_stream::<f64>(&device, &config, callback_sink, shared, health)
        }
        format => bail!("unsupported output sample format: {format}"),
    }?;
    stream.play().context("could not start output stream")?;

    Ok(OpenOutput {
        _stream: Some(stream),
        sample_rate,
        channels,
        sink: Some(sink),
        tap: recorded,
        reference: reference_rx,
    })
}

fn resolve_device(kind: DeviceKind, device_id: Option<&str>) -> Result<cpal::Device> {
    if device_id.is_none() || device_id == Some("default") {
        let host = cpal::default_host();
        return match kind {
            DeviceKind::Input => host
                .default_input_device()
                .context("no default input device"),
            DeviceKind::Output => host
                .default_output_device()
                .context("no default output device"),
        };
    }

    let serialized = device_id.expect("non-default device id checked above");
    let id = cpal::DeviceId::from_str(serialized).context("invalid audio device id")?;
    let host = cpal::host_from_id(id.host()).context("audio device host is unavailable")?;
    let device = host
        .device_by_id(&id)
        .with_context(|| format!("audio device not found: {serialized}"))?;
    let supports_kind = match kind {
        DeviceKind::Input => device.supports_input(),
        DeviceKind::Output => device.supports_output(),
    };
    if !supports_kind {
        bail!("audio device does not support {kind:?}: {serialized}");
    }
    Ok(device)
}

fn build_input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut producer: HeapProd<f32>,
    shared: AudioShared,
    health: AudioHealth,
) -> Result<cpal::Stream>
where
    T: SizedSample + Sample,
    f32: FromSample<T>,
{
    device
        .build_input_stream::<T, _, _>(
            *config,
            move |data, info| {
                let stamp = info.timestamp();
                shared.input_latency_us.store(
                    stamp
                        .callback
                        .checked_duration_since(stamp.capture)
                        .map_or(u64::MAX, |d| d.as_micros().min(500_000) as u64),
                    std::sync::atomic::Ordering::Relaxed,
                );
                for frame in data.chunks_exact(channels) {
                    let mono =
                        frame.iter().copied().map(f32::from_sample).sum::<f32>() / channels as f32;
                    // The callback must never block; newest samples are dropped on overflow.
                    let _ = producer.try_push(mono);
                }
            },
            move |error| {
                eprintln!("input stream error: {error}");
                health.report_failure("input stream", error);
            },
            None,
        )
        .context("could not build input stream")
}

/// The playout queue's callback side, optionally copying what it plays.
struct TappedSource {
    source: OutputSource,
    tap: Option<HeapProd<f32>>,
    reference: Option<HeapProd<f32>>,
    channels: usize,
}

impl TappedSource {
    fn fill(&mut self, output: &mut [f32], suppressed: bool) -> usize {
        self.source.fill(output, suppressed);
        if let Some(tap) = self.tap.as_mut() {
            // Never blocks; a recorder that falls a second behind loses audio.
            tap.push_iter(output.iter().step_by(self.channels).copied());
        }
        if let Some(reference) = self.reference.as_mut() {
            let frames = output.len() / self.channels;
            let written = reference.push_iter(output.iter().step_by(self.channels).copied());
            frames - written
        } else {
            0
        }
    }
}

fn build_output_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mut source: TappedSource,
    shared: AudioShared,
    health: AudioHealth,
) -> Result<cpal::Stream>
where
    T: SizedSample + Sample + FromSample<f32>,
{
    let mut period = Vec::new();
    device
        .build_output_stream::<T, _, _>(
            *config,
            move |data, info| {
                let stamp = info.timestamp();
                shared.output_latency_us.store(
                    stamp
                        .playback
                        .checked_duration_since(stamp.callback)
                        .map_or(u64::MAX, |d| d.as_micros().min(500_000) as u64),
                    std::sync::atomic::Ordering::Relaxed,
                );
                // Grows once to the device period, then is reused.
                period.resize(data.len(), 0.0);
                let dropped = source.fill(&mut period, shared.speaker_suppressed());
                shared
                    .reference_dropped
                    .fetch_add(dropped as u64, std::sync::atomic::Ordering::Relaxed);
                for (destination, sample) in data.iter_mut().zip(&period) {
                    *destination = T::from_sample(*sample);
                }
            },
            move |error| {
                eprintln!("output stream error: {error}");
                health.report_failure("output stream", error);
            },
            None,
        )
        .context("could not build output stream")
}

#[cfg(test)]
mod tests {
    use super::{playout_queue, realtime_buffer_size, DeviceKind};
    use cpal::{BufferSize, SupportedBufferSize};

    #[test]
    fn requests_device_callbacks_of_the_given_period() {
        let range = SupportedBufferSize::Range {
            min: 1,
            max: u32::MAX,
        };
        assert_eq!(
            realtime_buffer_size(44_100, 10, &range),
            BufferSize::Fixed(441)
        );
        assert_eq!(
            realtime_buffer_size(48_000, 10, &range),
            BufferSize::Fixed(480)
        );
        assert_eq!(
            realtime_buffer_size(44_100, 30, &range),
            BufferSize::Fixed(1_323)
        );
    }

    #[test]
    fn callback_size_respects_device_limits() {
        assert_eq!(
            realtime_buffer_size(
                48_000,
                10,
                &SupportedBufferSize::Range {
                    min: 512,
                    max: 1024
                }
            ),
            BufferSize::Fixed(512)
        );
        assert_eq!(
            realtime_buffer_size(
                48_000,
                10,
                &SupportedBufferSize::Range { min: 64, max: 256 }
            ),
            BufferSize::Fixed(256)
        );
        assert_eq!(
            realtime_buffer_size(48_000, 10, &SupportedBufferSize::Unknown),
            BufferSize::Default
        );
    }

    #[test]
    fn parses_device_kinds() {
        assert_eq!(DeviceKind::parse("input").unwrap(), DeviceKind::Input);
        assert_eq!(DeviceKind::parse("output").unwrap(), DeviceKind::Output);
        assert!(DeviceKind::parse("camera").is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prefers_pulseaudio_when_its_server_is_available() {
        if cpal::available_hosts().contains(&cpal::HostId::PulseAudio) {
            assert_eq!(cpal::default_host().id(), cpal::HostId::PulseAudio);
        }
    }

    #[test]
    fn playout_wait_counts_the_queue_or_the_priming() {
        // 1 kHz keeps the numbers small: a dry queue is primed with 60 frames.
        let (mut sink, _source) = playout_queue(1_000, 2);
        assert_eq!(sink.wait().as_millis(), 60);
        sink.push_interleaved(&[1.0; 20]);
        assert_eq!(sink.wait().as_millis(), 70);
    }

    #[test]
    fn playout_queue_primes_silence_whenever_it_runs_dry() {
        // 1 kHz keeps the numbers small: 60 ms of priming is 60 frames.
        let (mut sink, mut source) = playout_queue(1_000, 2);
        sink.push_interleaved(&[1.0, 1.0]);
        // A queue that still holds audio is not primed again.
        sink.push_interleaved(&[2.0, 2.0]);
        let mut output = vec![9.0; 126];
        source.fill(&mut output, false);
        assert!(output[..120].iter().all(|sample| *sample == 0.0));
        assert_eq!(&output[120..], &[1.0, 1.0, 2.0, 2.0, 0.0, 0.0]);

        // After an underrun, the next audio is cushioned again.
        sink.push_interleaved(&[3.0, 3.0]);
        let mut output = vec![9.0; 122];
        source.fill(&mut output, false);
        assert!(output[..120].iter().all(|sample| *sample == 0.0));
        assert_eq!(&output[120..], &[3.0, 3.0]);
    }

    #[test]
    fn playout_queue_keeps_frames_whole_when_full() {
        let (mut sink, mut source) = playout_queue(1_000, 2);
        // 500 ms of capacity = 1000 samples, 120 of which are priming.
        sink.push_interleaved(&vec![0.5; 2_000]);
        let mut output = vec![0.0; 1_002];
        source.fill(&mut output, false);
        assert_eq!(output.iter().filter(|sample| **sample == 0.5).count(), 880);
        assert_eq!(output[1_000..], [0.0, 0.0]);
    }

    #[test]
    fn playout_queue_drains_while_suppressed() {
        let (mut sink, mut source) = playout_queue(1_000, 2);
        sink.push_interleaved(&[1.0, 1.0]);
        let mut output = vec![1.0; 122];
        source.fill(&mut output, true);
        assert!(output.iter().all(|sample| *sample == 0.0));
        source.fill(&mut output, false);
        assert!(output.iter().all(|sample| *sample == 0.0));
    }
    #[test]
    fn callback_reference_matches_priming_underflow_and_suppression() {
        use ringbuf::traits::{Consumer, Split};
        use ringbuf::HeapRb;
        let (mut sink, source) = playout_queue(1000, 2);
        let (reference, mut tap) = HeapRb::new(100).split();
        let mut source = super::TappedSource {
            source,
            tap: None,
            reference: Some(reference),
            channels: 2,
        };
        sink.push_interleaved(&[0.5, 0.5, -0.25, -0.25]);
        let mut output = [9.0; 128];
        assert_eq!(source.fill(&mut output, false), 0);
        let mut played = [9.0; 64];
        assert_eq!(tap.pop_slice(&mut played), 64);
        assert_eq!(
            played.to_vec(),
            output.iter().step_by(2).copied().collect::<Vec<_>>()
        );
        assert!(played[..60].iter().all(|s| *s == 0.0));
        assert_eq!(&played[60..], &[0.5, -0.25, 0.0, 0.0]);
        sink.push_interleaved(&[1.0; 128]);
        assert_eq!(source.fill(&mut output, true), 0);
        assert_eq!(tap.pop_slice(&mut played), 64);
        assert!(played.iter().all(|s| *s == 0.0));
        // A slow consumer cannot block the callback: overflow is counted.
        source.fill(&mut output, false);
        assert_eq!(source.fill(&mut output, false), 28);
    }
}
