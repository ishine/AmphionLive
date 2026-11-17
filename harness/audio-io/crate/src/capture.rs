use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result};
use bytes::Bytes;
use opus::{Application, Bitrate, Channels, Encoder};
use ringbuf::traits::{Consumer, Observer};
use ringbuf::HeapCons;
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use webrtc::media::Sample;

use crate::audio::{AudioHealth, AudioShared, PROCESSING_BLOCK_SAMPLES, PROCESSING_SAMPLE_RATE};
use crate::devices::OpenInput;
use crate::ipc::{AudioEvent, Outbound};
use crate::peer::AudioSendHandle;
use crate::recording::LiveRecording;
use tokio::sync::mpsc::UnboundedSender;

const OPUS_FRAME_SAMPLES: usize = PROCESSING_BLOCK_SAMPLES * 2;
const OPUS_BITRATE: i32 = 32_000;
const OPUS_MAX_PACKET_BYTES: usize = 1_275;
const CAPTURE_POLL_INTERVAL: Duration = Duration::from_millis(2);
const RTP_FRAME_DURATION: Duration = Duration::from_millis(20);

/// How capture treats microphone audio beyond sending it.
pub struct CaptureOptions {
    /// Run AEC, noise suppression, and gain control.
    pub processing: bool,
    pub recording: Option<LiveRecording>,
    pub reference: Option<ReferenceCapture>,
    pub events: UnboundedSender<Outbound>,
}

pub struct Capture {
    _input: OpenInput,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl Capture {
    pub fn start(
        mut input: OpenInput,
        sender: AudioSendHandle,
        shared: AudioShared,
        health: AudioHealth,
        runtime: tokio::runtime::Handle,
        options: CaptureOptions,
    ) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let sample_rate = input.sample_rate;
        let samples = input.take_samples();
        let worker = thread::Builder::new()
            .name("livecode-capture".to_owned())
            .spawn(move || {
                if let Err(error) = run_capture(
                    samples,
                    sample_rate,
                    sender,
                    shared,
                    runtime,
                    options,
                    &worker_stop,
                ) {
                    eprintln!("capture pipeline stopped: {error:#}");
                    health.report_failure("capture pipeline", format!("{error:#}"));
                }
            })
            .context("could not start capture worker")?;

        Ok(Self {
            _input: input,
            stop,
            worker: Some(worker),
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            if worker.join().is_err() {
                eprintln!("capture worker panicked");
            }
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_capture(
    mut samples: ringbuf::HeapCons<f32>,
    sample_rate: u32,
    sender: AudioSendHandle,
    shared: AudioShared,
    runtime: tokio::runtime::Handle,
    options: CaptureOptions,
    stop: &AtomicBool,
) -> Result<()> {
    let CaptureOptions {
        processing,
        mut recording,
        mut reference,
        events,
    } = options;
    let mut converter = RateConverter::new(sample_rate)?;
    let mut source = VecDeque::new();
    let mut at_48k = VecDeque::new();
    let mut read_buffer = [0.0_f32; 2_048];
    let mut capture_block = [0.0_f32; PROCESSING_BLOCK_SAMPLES];
    let mut processed_block = [0.0_f32; PROCESSING_BLOCK_SAMPLES];
    let mut opus_frame = Vec::with_capacity(OPUS_FRAME_SAMPLES);
    let mut opus_packet = [0_u8; OPUS_MAX_PACKET_BYTES];
    let mut encoder = Encoder::new(PROCESSING_SAMPLE_RATE, Channels::Mono, Application::Voip)
        .context("could not create Opus encoder")?;
    encoder
        .set_bitrate(Bitrate::Bits(OPUS_BITRATE))
        .context("could not set Opus bitrate")?;
    encoder
        .set_inband_fec(true)
        .context("could not enable Opus in-band FEC")?;

    while !stop.load(Ordering::Relaxed) {
        if skip_stale_capture(&mut samples, &mut source, &mut at_48k, sample_rate).is_some() {
            converter = RateConverter::new(sample_rate)?;
            opus_frame.clear();
        }
        let read = samples.pop_slice(&mut read_buffer);
        source.extend(read_buffer[..read].iter().copied());
        converter.process_available(&mut source, &mut at_48k)?;

        if let Some(reference) = &mut reference {
            reference.drain(&shared)?;
        }
        while at_48k.len() >= PROCESSING_BLOCK_SAMPLES {
            for sample in &mut capture_block {
                *sample = at_48k.pop_front().expect("block length checked");
            }
            if !processing {
                processed_block = capture_block;
            } else {
                if let Some(stats) = shared.capture(
                    &capture_block,
                    &mut processed_block,
                    (capture_backlog(&samples, &source, &at_48k, sample_rate)
                        + duration_of(PROCESSING_BLOCK_SAMPLES, PROCESSING_SAMPLE_RATE))
                    .as_secs_f64()
                        * 1000.0,
                )? {
                    let _ = events.send(Outbound::Audio(AudioEvent::AecStats { stats }));
                }
            }
            shared.observe_microphone(&processed_block);
            if let Some(active) = recording.as_mut() {
                let muted = shared.microphone_muted();
                let user = if muted {
                    &[0.0; PROCESSING_BLOCK_SAMPLES]
                } else {
                    &processed_block
                };
                // A broken recording must not take the conversation down with it.
                if let Err(error) = active.record(user, &shared) {
                    eprintln!("recording stopped: {error:#}");
                    recording = None;
                }
            }

            // A muted or push-to-talk microphone sends silence, not nothing: the
            // Codex realtime server closes a session that gets no audio for ~30 s.
            if shared.microphone_muted() {
                opus_frame.extend_from_slice(&[0.0; PROCESSING_BLOCK_SAMPLES]);
            } else {
                opus_frame.extend_from_slice(&processed_block);
            }
            if opus_frame.len() == OPUS_FRAME_SAMPLES {
                let encoded = encoder
                    .encode_float(&opus_frame, &mut opus_packet)
                    .context("Opus encoding failed")?;
                let sample = Sample {
                    data: Bytes::copy_from_slice(&opus_packet[..encoded]),
                    duration: RTP_FRAME_DURATION,
                    ..Default::default()
                };
                runtime
                    .block_on(sender.track.write_sample(&sample))
                    .context("could not send microphone audio")?;
                opus_frame.clear();
            }
        }

        if read == 0 {
            thread::sleep(CAPTURE_POLL_INTERVAL);
        }
    }

    if let Some(mut active) = recording {
        active.finish()?;
    }
    Ok(())
}

/// Capture that falls this far behind skips to the newest audio, as Codex's
/// voice host drops audio it is too late to send: speech heard late would reach
/// the voice after the moment it belongs to.
const MAX_CAPTURE_LAG: Duration = Duration::from_millis(160);
/// How much of the newest audio a skip keeps.
const CAPTURE_KEEP_ON_LAG: Duration = Duration::from_millis(20);

pub(crate) fn duration_of(samples: usize, sample_rate: u32) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(sample_rate))
}

/// Audio captured but not yet processed: the device queue, then what waits
/// for the resampler at the device rate, then 48 kHz samples short of a block.
pub(crate) fn capture_backlog(
    samples: &HeapCons<f32>,
    source: &VecDeque<f32>,
    at_48k: &VecDeque<f32>,
    sample_rate: u32,
) -> Duration {
    duration_of(samples.occupied_len() + source.len(), sample_rate)
        + duration_of(at_48k.len(), PROCESSING_SAMPLE_RATE)
}

/// Drops stale audio when capture fell behind; returns how far behind it was.
/// The caller then restarts its resampler and drops partly built output.
pub(crate) fn skip_stale_capture(
    samples: &mut HeapCons<f32>,
    source: &mut VecDeque<f32>,
    at_48k: &mut VecDeque<f32>,
    sample_rate: u32,
) -> Option<Duration> {
    let lag = capture_backlog(samples, source, at_48k, sample_rate);
    if lag <= MAX_CAPTURE_LAG {
        return None;
    }
    let keep = (CAPTURE_KEEP_ON_LAG.as_secs_f64() * f64::from(sample_rate)) as usize;
    let stale = samples.occupied_len().saturating_sub(keep);
    samples.skip(stale);
    source.clear();
    at_48k.clear();
    eprintln!(
        "[livecode:audio] capture fell {} ms behind; skipped to the newest audio",
        lag.as_millis()
    );
    Some(lag)
}

/// Drains samples tapped after priming, underflow and speaker suppression.
/// Processing stays on the worker, never in the device callback.
pub struct ReferenceCapture {
    samples: ringbuf::HeapCons<f32>,
    converter: RateConverter,
    source: VecDeque<f32>,
    converted: VecDeque<f32>,
}
impl ReferenceCapture {
    pub fn new(samples: ringbuf::HeapCons<f32>, rate: u32) -> Result<Self> {
        Ok(Self {
            samples,
            converter: RateConverter::new(rate)?,
            source: VecDeque::new(),
            converted: VecDeque::new(),
        })
    }
    pub fn drain(&mut self, shared: &AudioShared) -> Result<()> {
        let mut read = [0.0; 2048];
        loop {
            let count = self.samples.pop_slice(&mut read);
            if count == 0 {
                break;
            }
            self.source.extend(&read[..count]);
        }
        self.converter
            .process_available(&mut self.source, &mut self.converted)?;
        while self.converted.len() >= PROCESSING_BLOCK_SAMPLES {
            let mut block = [0.0; PROCESSING_BLOCK_SAMPLES];
            for sample in &mut block {
                *sample = self.converted.pop_front().unwrap();
            }
            shared.render(&block, 0.0, true)?;
        }
        Ok(())
    }
}

pub(crate) enum RateConverter {
    Passthrough,
    Resampling(Box<Fft<f32>>),
}

impl RateConverter {
    pub(crate) fn new(input_rate: u32) -> Result<Self> {
        if input_rate == PROCESSING_SAMPLE_RATE {
            return Ok(Self::Passthrough);
        }
        let chunk_size = (input_rate as usize / 100).max(1);
        Fft::new(
            input_rate as usize,
            PROCESSING_SAMPLE_RATE as usize,
            chunk_size,
            1,
            FixedSync::Input,
        )
        .context("could not create capture resampler")
        .map(Box::new)
        .map(Self::Resampling)
    }

    pub(crate) fn process_available(
        &mut self,
        source: &mut VecDeque<f32>,
        destination: &mut VecDeque<f32>,
    ) -> Result<()> {
        match self {
            Self::Passthrough => destination.append(source),
            Self::Resampling(resampler) => {
                let needed = resampler.input_frames_next();
                while source.len() >= needed {
                    let input: Vec<f32> = source.drain(..needed).collect();
                    let mut output = vec![0.0_f32; resampler.output_frames_max()];
                    let input_adapter = InterleavedSlice::new(&input, 1, needed)
                        .context("invalid resampler input buffer")?;
                    let output_capacity = output.len();
                    let mut output_adapter =
                        InterleavedSlice::new_mut(&mut output, 1, output_capacity)
                            .context("invalid resampler output buffer")?;
                    let (_, produced) = resampler
                        .process_into_buffer(&input_adapter, &mut output_adapter, None)
                        .context("capture resampling failed")?;
                    destination.extend(output[..produced].iter().copied());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use ringbuf::traits::{Consumer, Observer, Producer, Split};
    use ringbuf::HeapRb;

    use super::{skip_stale_capture, RateConverter};

    #[test]
    fn skips_to_the_newest_audio_when_capture_falls_behind() {
        // 1 kHz keeps the numbers small: one sample is one millisecond.
        let (mut producer, mut samples) = HeapRb::<f32>::new(1_000).split();
        let mut source = VecDeque::new();
        let mut at_48k = VecDeque::new();
        producer.push_slice(&[0.0; 100]);
        assert!(skip_stale_capture(&mut samples, &mut source, &mut at_48k, 1_000).is_none());
        assert_eq!(samples.occupied_len(), 100);

        producer.push_slice(&[1.0; 100]);
        source.extend([0.5; 10]);
        let lag = skip_stale_capture(&mut samples, &mut source, &mut at_48k, 1_000).unwrap();
        assert_eq!(lag.as_millis(), 210);
        // The newest 20 ms stay; everything older is gone.
        assert_eq!(samples.occupied_len(), 20);
        assert!(samples.iter().all(|sample| *sample == 1.0));
        assert!(source.is_empty());
    }

    #[test]
    fn passthrough_preserves_48khz_samples() {
        let mut converter = RateConverter::new(48_000).unwrap();
        let mut source = VecDeque::from(vec![0.1, -0.2, 0.3]);
        let mut destination = VecDeque::new();
        converter
            .process_available(&mut source, &mut destination)
            .unwrap();
        assert!(source.is_empty());
        assert_eq!(destination, VecDeque::from(vec![0.1, -0.2, 0.3]));
    }

    #[test]
    fn resamples_ten_milliseconds_to_48khz() {
        let mut converter = RateConverter::new(44_100).unwrap();
        let mut source = VecDeque::from(vec![0.25; 441]);
        let mut destination = VecDeque::new();
        converter
            .process_available(&mut source, &mut destination)
            .unwrap();
        assert!(source.is_empty());
        assert_eq!(destination.len(), 480);
    }
}
