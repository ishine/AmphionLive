use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use ringbuf::traits::Consumer;
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use tokio::sync::{mpsc, watch};

use crate::audio::{AudioHealth, AudioShared, PROCESSING_BLOCK_SAMPLES, PROCESSING_SAMPLE_RATE};
use crate::capture::{
    capture_backlog, duration_of, skip_stale_capture, RateConverter, ReferenceCapture,
};
use crate::devices::{OpenInput, OpenOutput, OutputSink};
use crate::ipc::{AudioEvent, Outbound, TransportEvent};
use crate::playout::{interleave_mono, OutputRateConverter};
use crate::recording::LiveRecording;

/// Frame the playout resampler is configured for; the wire frame size varies
/// with the sample rate, so this only has to be a block the resampler accepts.
const PCM_FRAME_SAMPLES: usize = 480;
const CAPTURE_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(2);
/// How often queued speech moves to the device, and how much the device queue
/// holds ahead of playback. The target stays well under the queue's 500 ms.
const PLAYOUT_PACE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);
const PLAYOUT_TARGET_MILLIS: usize = 120;

pub struct RawCaptureOptions {
    pub pcm_sample_rate: u32,
    pub processing: bool,
    pub recording: Option<LiveRecording>,
    pub reference: Option<ReferenceCapture>,
}

pub struct RawCapture {
    _input: OpenInput,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl RawCapture {
    pub fn start(
        mut input: OpenInput,
        events: mpsc::UnboundedSender<Outbound>,
        shared: AudioShared,
        health: AudioHealth,
        options: RawCaptureOptions,
    ) -> Result<Self> {
        if options.pcm_sample_rate == 0 {
            anyhow::bail!("raw PCM sample rate must be greater than zero");
        }
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let sample_rate = input.sample_rate;
        let samples = input.take_samples();
        let worker = thread::Builder::new()
            .name("livecode-raw-capture".to_owned())
            .spawn(move || {
                if let Err(error) =
                    run_capture(samples, sample_rate, events, shared, &worker_stop, options)
                {
                    eprintln!("raw capture pipeline stopped: {error:#}");
                    health.report_failure("raw capture pipeline", format!("{error:#}"));
                }
            })
            .context("could not start raw capture worker")?;
        Ok(Self {
            _input: input,
            stop,
            worker: Some(worker),
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for RawCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_capture(
    mut samples: ringbuf::HeapCons<f32>,
    sample_rate: u32,
    events: mpsc::UnboundedSender<Outbound>,
    shared: AudioShared,
    stop: &AtomicBool,
    options: RawCaptureOptions,
) -> Result<()> {
    let RawCaptureOptions {
        pcm_sample_rate,
        processing,
        mut recording,
        mut reference,
    } = options;
    let pcm_frame_samples = (pcm_sample_rate / 50).max(1) as usize;
    let mut converter = RateConverter::new(sample_rate)?;
    let mut source = VecDeque::new();
    let mut at_48k = VecDeque::new();
    let mut read_buffer = [0.0_f32; 2_048];
    let mut capture_block = [0.0_f32; PROCESSING_BLOCK_SAMPLES];
    let mut processed_block = [0.0_f32; PROCESSING_BLOCK_SAMPLES];
    let mut pcm = Vec::with_capacity(pcm_frame_samples);
    let mut resampler = Fft::new(
        PROCESSING_SAMPLE_RATE as usize,
        pcm_sample_rate as usize,
        PROCESSING_BLOCK_SAMPLES,
        1,
        FixedSync::Input,
    )
    .context("could not create raw capture resampler")?;

    while !stop.load(Ordering::Relaxed) {
        if skip_stale_capture(&mut samples, &mut source, &mut at_48k, sample_rate).is_some() {
            converter = RateConverter::new(sample_rate)?;
            pcm.clear();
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
            } else if let Some(stats) = shared.capture(
                &capture_block,
                &mut processed_block,
                (capture_backlog(&samples, &source, &at_48k, sample_rate)
                    + duration_of(PROCESSING_BLOCK_SAMPLES, PROCESSING_SAMPLE_RATE))
                .as_secs_f64()
                    * 1000.0,
            )? {
                let _ = events.send(Outbound::Audio(AudioEvent::AecStats { stats }));
            }
            if let Some(active) = recording.as_mut() {
                let user = if shared.microphone_muted() {
                    &[0.0; PROCESSING_BLOCK_SAMPLES]
                } else {
                    &processed_block
                };
                if let Err(error) = active.record(user, &shared) {
                    eprintln!("recording stopped: {error:#}");
                    recording = None;
                }
            }
            shared.observe_microphone(&processed_block);
            if shared.microphone_muted() {
                pcm.clear();
                continue;
            }
            let input = InterleavedSlice::new(&processed_block, 1, processed_block.len())
                .context("invalid raw capture input buffer")?;
            let mut output = vec![0.0_f32; resampler.output_frames_max()];
            let output_capacity = output.len();
            let mut output_adapter = InterleavedSlice::new_mut(&mut output, 1, output_capacity)
                .context("invalid raw capture output buffer")?;
            let (_, produced) = resampler
                .process_into_buffer(&input, &mut output_adapter, None)
                .context("raw capture resampling failed")?;
            pcm.extend(
                output[..produced]
                    .iter()
                    .map(|sample| (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16),
            );
            if pcm.len() >= pcm_frame_samples {
                let mut bytes = Vec::with_capacity(pcm_frame_samples * 2);
                for sample in pcm.drain(..pcm_frame_samples) {
                    bytes.extend_from_slice(&sample.to_le_bytes());
                }
                let message = serde_json::json!({
                    "type": "audio.input",
                    "audio": STANDARD.encode(bytes),
                });
                if events
                    .send(Outbound::Transport(TransportEvent::Data { message }))
                    .is_err()
                {
                    return Ok(());
                }
            }
        }
        if read == 0 {
            thread::sleep(CAPTURE_POLL_INTERVAL);
        }
    }
    if let Some(mut recording) = recording {
        recording.finish()?;
    }
    Ok(())
}

pub struct RawPlayout {
    _output: OpenOutput,
    input: mpsc::UnboundedSender<Vec<i16>>,
    stop: watch::Sender<bool>,
    worker: Option<tokio::task::JoinHandle<()>>,
}

impl RawPlayout {
    pub fn start(
        mut output: OpenOutput,
        shared: AudioShared,
        health: AudioHealth,
        pcm_sample_rate: u32,
    ) -> Result<Self> {
        let sink = output.take_sink();
        let pipeline = RawPlayoutPipeline::new(
            pcm_sample_rate,
            output.sample_rate,
            output.channels,
            sink,
            shared,
        )?;
        let (input, input_rx) = mpsc::unbounded_channel();
        let (stop, stop_rx) = watch::channel(false);
        let worker = tokio::spawn(async move {
            if let Err(error) = run_playout(input_rx, stop_rx, pipeline).await {
                eprintln!("raw playout pipeline stopped: {error:#}");
                health.report_failure("raw playout pipeline", format!("{error:#}"));
            }
        });
        Ok(Self {
            _output: output,
            input,
            stop,
            worker: Some(worker),
        })
    }

    pub fn push_base64(&self, value: &str) -> Result<()> {
        let bytes = STANDARD
            .decode(value)
            .context("raw audio is not valid base64")?;
        if bytes.len() % 2 != 0 {
            anyhow::bail!("raw audio has an odd byte length");
        }
        let samples = bytes
            .chunks_exact(2)
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
            .collect();
        self.input
            .send(samples)
            .map_err(|_| anyhow::anyhow!("raw playout worker stopped"))
    }

    pub async fn stop(&mut self) {
        let _ = self.stop.send(true);
        if let Some(worker) = self.worker.take() {
            let _ = worker.await;
        }
    }
}

impl Drop for RawPlayout {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
    }
}

async fn run_playout(
    mut input: mpsc::UnboundedReceiver<Vec<i16>>,
    mut stop: watch::Receiver<bool>,
    mut pipeline: RawPlayoutPipeline,
) -> Result<()> {
    let mut pacer = tokio::time::interval(PLAYOUT_PACE_INTERVAL);
    pacer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() { return Ok(()); }
            }
            packet = input.recv() => {
                let Some(packet) = packet else { return Ok(()); };
                pipeline.receive(&packet)?;
            }
            _ = pacer.tick() => pipeline.render()?,
        }
    }
}

/// Brings frontend PCM to the processing rate for the echo canceller, then to
/// the device's rate and channel count, the same way the Opus path does.
///
/// A WebSocket frontend can send speech faster than real time. Received audio
/// waits here and moves to the device queue only as the device drains it, so a
/// long reply is never cut at the queue's capacity and the echo canceller sees
/// each block when it is played rather than when it arrived.
struct RawPlayoutPipeline {
    resampler: Fft<f32>,
    queued: VecDeque<f32>,
    processed: VecDeque<f32>,
    converter: OutputRateConverter,
    output_channels: usize,
    target_frames: usize,
    sink: OutputSink,
    shared: AudioShared,
}

impl RawPlayoutPipeline {
    fn new(
        pcm_sample_rate: u32,
        output_rate: u32,
        output_channels: usize,
        sink: OutputSink,
        shared: AudioShared,
    ) -> Result<Self> {
        if pcm_sample_rate == 0 {
            anyhow::bail!("raw PCM sample rate must be greater than zero");
        }
        let resampler = Fft::new(
            pcm_sample_rate as usize,
            PROCESSING_SAMPLE_RATE as usize,
            PCM_FRAME_SAMPLES,
            1,
            FixedSync::Input,
        )
        .context("could not create raw playout resampler")?;
        Ok(Self {
            resampler,
            queued: VecDeque::new(),
            processed: VecDeque::new(),
            converter: OutputRateConverter::new(output_rate)?,
            output_channels,
            target_frames: output_rate as usize * PLAYOUT_TARGET_MILLIS / 1_000,
            sink,
            shared,
        })
    }

    fn receive(&mut self, packet: &[i16]) -> Result<()> {
        self.queued
            .extend(packet.iter().map(|sample| *sample as f32 / i16::MAX as f32));
        while self.queued.len() >= PCM_FRAME_SAMPLES {
            let input: Vec<f32> = self.queued.drain(..PCM_FRAME_SAMPLES).collect();
            let input_adapter = InterleavedSlice::new(&input, 1, input.len())
                .context("invalid raw playout input buffer")?;
            let mut output = vec![0.0_f32; self.resampler.output_frames_max()];
            let output_capacity = output.len();
            let mut output_adapter = InterleavedSlice::new_mut(&mut output, 1, output_capacity)
                .context("invalid raw playout output buffer")?;
            let (_, produced) = self
                .resampler
                .process_into_buffer(&input_adapter, &mut output_adapter, None)
                .context("raw playout resampling failed")?;
            self.processed.extend(&output[..produced]);
        }
        self.render()
    }

    /// Tops the device queue up to the target with whole processing blocks.
    fn render(&mut self) -> Result<()> {
        // A barge-in drops the reply the device is draining; drop what waits behind it too.
        if self.shared.speaker_suppressed() {
            self.queued.clear();
            self.processed.clear();
            return Ok(());
        }
        while self.processed.len() >= PROCESSING_BLOCK_SAMPLES
            && self.sink.queued_frames() < self.target_frames
        {
            let block: Vec<f32> = self.processed.drain(..PROCESSING_BLOCK_SAMPLES).collect();
            self.shared.observe_speaker(&block);
            self.shared.render(
                block.as_slice().try_into().expect("10 ms block"),
                self.sink.delay_ms(),
                false,
            )?;
            let mut at_device_rate = Vec::new();
            self.converter.process_block(&block, &mut at_device_rate)?;
            let interleaved = interleave_mono(&at_device_rate, self.output_channels);
            // The canceller hears this block now; the speaker plays it after the queue.
            self.shared.record_render_wait(self.sink.wait());
            self.sink.push_interleaved(&interleaved);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rubato::audioadapter_buffers::direct::InterleavedSlice;
    use rubato::{Fft, FixedSync, Resampler};

    use super::{RawPlayoutPipeline, PCM_FRAME_SAMPLES, PROCESSING_SAMPLE_RATE};
    use crate::audio::AudioShared;
    use crate::devices::playout_queue;

    /// A 2 s burst, four times the device queue, has to play out in full on a
    /// stereo 44.1 kHz device, both channels equal. Writing mono into a stereo
    /// queue would halve it; pushing the burst at once would cut it at 500 ms.
    #[test]
    fn playout_paces_a_burst_at_the_device_rate_and_channels() {
        let (sink, mut source) = playout_queue(44_100, 2);
        let mut pipeline =
            RawPlayoutPipeline::new(24_000, 44_100, 2, sink, AudioShared::new().unwrap()).unwrap();
        pipeline.receive(&vec![8_000_i16; 48_000]).unwrap();

        let mut audible = 0;
        let mut period = vec![0.0_f32; 2 * 441];
        for _ in 0..300 {
            pipeline.render().unwrap();
            source.fill(&mut period, false);
            assert!(period.chunks_exact(2).all(|frame| frame[0] == frame[1]));
            audible += period
                .chunks_exact(2)
                .filter(|frame| frame[0].abs() > 0.01)
                .count();
        }
        // The resamplers hold back a few milliseconds of the tail.
        assert!((86_000..=88_200).contains(&audible), "{audible} frames");
    }

    /// Speech queued behind a barge-in must not resume once the speaker is restored.
    #[test]
    fn suppressing_the_speaker_drops_queued_speech() {
        let (sink, mut source) = playout_queue(48_000, 1);
        let shared = AudioShared::new().unwrap();
        let mut pipeline =
            RawPlayoutPipeline::new(24_000, 48_000, 1, sink, shared.clone()).unwrap();
        pipeline.receive(&vec![8_000_i16; 48_000]).unwrap();

        shared.set_controls(false, true);
        pipeline.render().unwrap();
        shared.set_controls(false, false);
        let mut output = vec![0.0_f32; 48_000];
        source.fill(&mut output, false);
        pipeline.render().unwrap();
        source.fill(&mut output, false);
        assert!(output.iter().all(|sample| *sample == 0.0));
    }

    /// The playout resampler has to scale with the frontend's rate: 480 samples
    /// of 24 kHz audio is 10 ms, and 480 of 16 kHz is 15 ms.
    #[test]
    fn playout_resampler_follows_the_frontend_sample_rate() {
        for (rate, expected) in [(24_000, 960), (16_000, 1_440)] {
            let mut resampler = Fft::new(
                rate as usize,
                PROCESSING_SAMPLE_RATE as usize,
                PCM_FRAME_SAMPLES,
                1,
                FixedSync::Input,
            )
            .unwrap();
            let input = vec![0.25_f32; PCM_FRAME_SAMPLES];
            let adapter = InterleavedSlice::new(&input, 1, input.len()).unwrap();
            let mut output = vec![0.0_f32; resampler.output_frames_max()];
            let capacity = output.len();
            let mut destination = InterleavedSlice::new_mut(&mut output, 1, capacity).unwrap();
            let (_, produced) = resampler
                .process_into_buffer(&adapter, &mut destination, None)
                .unwrap();
            assert_eq!(produced, expected, "at {rate} Hz");
        }
    }
}
