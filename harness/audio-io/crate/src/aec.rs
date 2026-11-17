//! Shared live/replay DSP and an opt-in, ordered diagnostic trace.
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sonora::config::{
    AdaptiveDigital, EchoCanceller, GainController2, HighPassFilter, NoiseSuppression,
    NoiseSuppressionLevel, TransparentModeType,
};
use sonora::{AudioProcessing, Config, StreamConfig};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, SyncSender},
        Arc,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

pub const RATE: u32 = 48_000;
pub const BLOCK: usize = 480;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Settings {
    pub mode: String,
    pub reference: String,
    pub delay_mode: String,
    pub delay_ms: i32,
    pub noise_suppression: String,
    pub gain_control: bool,
    pub transparent_mode: String,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: "auto".into(),
            reference: "queued".into(),
            delay_mode: "measured".into(),
            delay_ms: 50,
            noise_suppression: "moderate".into(),
            gain_control: true,
            transparent_mode: "legacy".into(),
        }
    }
}
impl Settings {
    pub fn from_env() -> Result<Self> {
        let mut s = Self::default();
        for (key, value) in env::vars().filter(|(k, _)| {
            k.starts_with("LIVECODE_AEC") || k == "LIVECODE_NS" || k == "LIVECODE_AGC"
        }) {
            s.override_env(&key, &value)?;
        }
        // An explicit calibrated delay retains its historical fixed-delay meaning.
        if env::var_os("LIVECODE_AEC_DELAY_MS").is_some()
            && env::var_os("LIVECODE_AEC_DELAY_MODE").is_none()
        {
            s.delay_mode = "fixed".into();
        }
        s.validate()?;
        Ok(s)
    }
    pub fn override_env(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "LIVECODE_AEC" => self.mode = value.into(),
            "LIVECODE_AEC_REFERENCE" => self.reference = value.into(),
            "LIVECODE_AEC_DELAY_MODE" => self.delay_mode = value.into(),
            "LIVECODE_AEC_DELAY_MS" => {
                self.delay_ms = value
                    .parse()
                    .context("LIVECODE_AEC_DELAY_MS must be an integer from 0 to 500")?
            }
            "LIVECODE_NS" => self.noise_suppression = value.into(),
            "LIVECODE_AGC" => {
                self.gain_control = match value {
                    "on" => true,
                    "off" => false,
                    _ => bail!("LIVECODE_AGC must be on or off"),
                }
            }
            "LIVECODE_AEC_TRANSPARENT" => self.transparent_mode = value.into(),
            _ => (),
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        for (key, value, allowed) in [
            (
                "LIVECODE_AEC",
                self.mode.as_str(),
                &["auto", "on", "off"][..],
            ),
            (
                "LIVECODE_AEC_REFERENCE",
                self.reference.as_str(),
                &["queued", "callback"][..],
            ),
            (
                "LIVECODE_AEC_DELAY_MODE",
                self.delay_mode.as_str(),
                &["fixed", "measured"][..],
            ),
            (
                "LIVECODE_NS",
                self.noise_suppression.as_str(),
                &["off", "low", "moderate", "high", "very-high"][..],
            ),
            (
                "LIVECODE_AEC_TRANSPARENT",
                self.transparent_mode.as_str(),
                &["legacy", "hmm"][..],
            ),
        ] {
            if !allowed.contains(&value) {
                bail!("{key} must be one of {}", allowed.join(", "));
            }
        }
        if !(0..=500).contains(&self.delay_ms) {
            bail!("LIVECODE_AEC_DELAY_MS must be between 0 and 500");
        }
        Ok(())
    }
    pub fn build(&self) -> Result<AudioProcessing> {
        self.validate()?;
        let enabled = self.mode != "off";
        let ns_level = match self.noise_suppression.as_str() {
            "low" => NoiseSuppressionLevel::Low,
            "high" => NoiseSuppressionLevel::High,
            "very-high" => NoiseSuppressionLevel::VeryHigh,
            _ => NoiseSuppressionLevel::Moderate,
        };
        let mut apm = AudioProcessing::builder()
            .config(Config {
                echo_canceller: enabled.then(|| EchoCanceller {
                    transparent_mode: if self.transparent_mode == "hmm" {
                        TransparentModeType::Hmm
                    } else {
                        TransparentModeType::Legacy
                    },
                    ..Default::default()
                }),
                noise_suppression: (enabled && self.noise_suppression != "off").then_some(
                    NoiseSuppression {
                        level: ns_level,
                        ..Default::default()
                    },
                ),
                gain_controller2: (enabled && self.gain_control).then(|| GainController2 {
                    adaptive_digital: Some(AdaptiveDigital::default()),
                    ..Default::default()
                }),
                high_pass_filter: enabled.then(HighPassFilter::default),
                ..Default::default()
            })
            .echo_detector(enabled)
            .capture_config(StreamConfig::new(RATE, 1))
            .render_config(StreamConfig::new(RATE, 1))
            .build();
        apm.set_stream_delay_ms(self.delay_ms)?;
        Ok(apm)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AecStats {
    pub at: f64,
    pub enabled: bool,
    pub delay_hint_ms: i32,
    pub delay_ms: Option<i32>,
    pub delay_median_ms: Option<i32>,
    pub delay_standard_deviation_ms: Option<i32>,
    pub echo_return_loss: Option<f64>,
    pub echo_return_loss_enhancement: Option<f64>,
    pub divergent_filter_fraction: Option<f64>,
    pub residual_echo_likelihood: Option<f64>,
    pub residual_echo_likelihood_recent_max: Option<f64>,
    pub raw_microphone_peak: f32,
    pub microphone_peak: f32,
    pub speaker_peak: f32,
    pub reference_dropped_samples: u64,
    pub diagnostic_dropped_events: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceEvent {
    pub kind: String,
    pub index: u64,
    pub at_ms: f64,
    pub delay_ms: i32,
    pub queue_ms: f64,
    pub muted: bool,
}
enum TraceMessage {
    Render(TraceEvent, Box<[f32; BLOCK]>),
    Capture(TraceEvent, Box<[f32; BLOCK]>, Box<[f32; BLOCK]>),
    Stats(AecStats),
}
struct TraceWriter {
    sender: Option<SyncSender<TraceMessage>>,
    dropped: Arc<AtomicU64>,
    reference_dropped: Arc<AtomicU64>,
    worker: Option<JoinHandle<Result<()>>>,
}
impl TraceWriter {
    fn start(dir: &Path, settings: &Settings) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        // Never truncate an earlier diagnostic session.
        let open = |name: &str| -> Result<BufWriter<File>> {
            Ok(BufWriter::new(
                File::options()
                    .write(true)
                    .create_new(true)
                    .open(dir.join(name))
                    .with_context(|| {
                        format!("cannot create diagnostic file {}", dir.join(name).display())
                    })?,
            ))
        };
        let mut manifest = open("aec_manifest.json")?;
        serde_json::to_writer_pretty(
            &mut manifest,
            &serde_json::json!({"version":1,"sampleRate":RATE,"blockSamples":BLOCK,"settings":settings,"referenceClock":"ordered process_render calls; use aec_timing.jsonl, not capture sample offsets","rawClock":"same sample indices as user_processed.pcm","mutedCapture":"raw and processed tracks zeroed; replay across a mute is not bit-exact"}),
        )?;
        manifest.flush()?;
        let mut raw_pcm = open("user_raw.pcm")?;
        let mut processed_pcm = open("user_processed.pcm")?;
        let mut ref_pcm = open("render_ref.pcm")?;
        let mut raw_f32 = open("user_raw.f32")?;
        let mut ref_f32 = open("render_ref.f32")?;
        let mut timing = open("aec_timing.jsonl")?;
        let mut stats = open("aec_stats.jsonl")?;
        let mut completion = open("aec_complete.json")?;
        let (sender, receiver) = mpsc::sync_channel(2000);
        let dropped = Arc::new(AtomicU64::new(0));
        let worker_dropped = dropped.clone();
        let reference_dropped = Arc::new(AtomicU64::new(0));
        let worker_reference_dropped = reference_dropped.clone();
        let worker = thread::Builder::new().name("livecode-aec-recording".into()).spawn(move || {
            let mut renders = 0_u64;
            let mut captures = 0_u64;
            for message in receiver {
                match message {
                    TraceMessage::Render(event, block) => { write_audio(&mut ref_pcm, &block[..], false)?; write_audio(&mut ref_f32, &block[..], true)?; json_line(&mut timing, &event)?; renders += 1; },
                    TraceMessage::Capture(event, raw, processed) => { write_audio(&mut raw_pcm, &raw[..], false)?; write_audio(&mut raw_f32, &raw[..], true)?; write_audio(&mut processed_pcm, &processed[..], false)?; json_line(&mut timing, &event)?; captures += 1; },
                    TraceMessage::Stats(event) => { json_line(&mut stats, &event)?; stats.flush()?; },
                }
            }
            for writer in [&mut raw_pcm, &mut processed_pcm, &mut ref_pcm, &mut raw_f32, &mut ref_f32, &mut timing, &mut stats] { writer.flush()?; }
            json_line(&mut completion, &serde_json::json!({"captureBlocks":captures,"renderBlocks":renders,"droppedEvents":worker_dropped.load(Ordering::Relaxed),"referenceDroppedSamples":worker_reference_dropped.load(Ordering::Relaxed)}))?;
            completion.flush()?;
            Ok(())
        })?;
        Ok(Self {
            sender: Some(sender),
            dropped,
            reference_dropped,
            worker: Some(worker),
        })
    }
    fn send(&self, message: TraceMessage) {
        if self.sender.as_ref().unwrap().try_send(message).is_err()
            && self.dropped.fetch_add(1, Ordering::Relaxed) == 0
        {
            eprintln!("[livecode:audio] AEC diagnostics incomplete: writer stalled or failed");
        }
    }
}
impl Drop for TraceWriter {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            match worker.join() {
                Ok(Ok(())) => (),
                Ok(Err(e)) => eprintln!("AEC diagnostic write failed: {e:#}"),
                Err(_) => eprintln!("AEC diagnostic writer panicked"),
            }
        }
    }
}
pub fn json_line(writer: &mut impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *writer, value)?;
    writeln!(writer)?;
    Ok(())
}
pub fn write_audio(writer: &mut impl Write, samples: &[f32], float: bool) -> Result<()> {
    for &sample in samples {
        if float {
            writer.write_all(&sample.to_le_bytes())?;
        } else {
            writer
                .write_all(&((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())?;
        }
    }
    Ok(())
}

pub struct Processor {
    pub settings: Settings,
    apm: AudioProcessing,
    trace: Option<TraceWriter>,
    started: Instant,
    capture_blocks: u64,
    render_blocks: u64,
    raw_peak: f32,
    processed_peak: f32,
    render_peak: f32,
    pub delay_ms: i32,
}
impl Processor {
    pub fn new(settings: Settings, directory: Option<&Path>) -> Result<Self> {
        let apm = settings.build()?;
        let trace = directory
            .map(|p| TraceWriter::start(p, &settings))
            .transpose()?;
        let delay_ms = settings.delay_ms;
        Ok(Self {
            settings,
            apm,
            trace,
            started: Instant::now(),
            capture_blocks: 0,
            render_blocks: 0,
            raw_peak: 0.0,
            processed_peak: 0.0,
            render_peak: 0.0,
            delay_ms,
        })
    }
    pub fn render(&mut self, samples: &[f32; BLOCK], queue_ms: f64) -> Result<()> {
        let mut output = [0.0; BLOCK];
        self.apm
            .process_render_f32(&[samples], &mut [&mut output])?;
        self.render_peak = self.render_peak.max(peak(samples));
        if let Some(trace) = &self.trace {
            trace.send(TraceMessage::Render(
                self.event("render", self.render_blocks, queue_ms, false),
                Box::new(*samples),
            ));
        }
        self.render_blocks += 1;
        Ok(())
    }
    pub fn capture(
        &mut self,
        raw: &[f32; BLOCK],
        output: &mut [f32; BLOCK],
        delay_ms: i32,
        muted: bool,
        reference_dropped: u64,
    ) -> Result<Option<AecStats>> {
        self.delay_ms = delay_ms.clamp(0, 500);
        self.apm.set_stream_delay_ms(self.delay_ms)?;
        if self.settings.mode == "off" {
            *output = *raw;
        } else {
            self.apm.process_capture_f32(&[raw], &mut [output])?;
        }
        self.raw_peak = self.raw_peak.max(if muted { 0.0 } else { peak(raw) });
        self.processed_peak = self
            .processed_peak
            .max(if muted { 0.0 } else { peak(output) });
        if let Some(trace) = &self.trace {
            trace
                .reference_dropped
                .store(reference_dropped, Ordering::Relaxed);
            trace.send(TraceMessage::Capture(
                self.event("capture", self.capture_blocks, 0.0, muted),
                Box::new(if muted { [0.0; BLOCK] } else { *raw }),
                Box::new(if muted { [0.0; BLOCK] } else { *output }),
            ));
        }
        self.capture_blocks += 1;
        if self.capture_blocks % 100 != 0 {
            return Ok(None);
        }
        let s = self.apm.statistics();
        let enabled = self.settings.mode != "off";
        let event = AecStats {
            at: self.capture_blocks as f64 / 100.0,
            enabled,
            delay_hint_ms: self.delay_ms,
            delay_ms: enabled.then_some(s.delay_ms).flatten(),
            delay_median_ms: s.delay_median_ms,
            delay_standard_deviation_ms: s.delay_standard_deviation_ms,
            echo_return_loss: s.echo_return_loss,
            echo_return_loss_enhancement: s.echo_return_loss_enhancement,
            divergent_filter_fraction: s.divergent_filter_fraction,
            residual_echo_likelihood: s.residual_echo_likelihood,
            residual_echo_likelihood_recent_max: s.residual_echo_likelihood_recent_max,
            raw_microphone_peak: self.raw_peak,
            microphone_peak: self.processed_peak,
            speaker_peak: self.render_peak,
            reference_dropped_samples: reference_dropped,
            diagnostic_dropped_events: self
                .trace
                .as_ref()
                .map_or(0, |t| t.dropped.load(Ordering::Relaxed)),
        };
        self.raw_peak = 0.0;
        self.processed_peak = 0.0;
        self.render_peak = 0.0;
        if let Some(trace) = &self.trace {
            trace.send(TraceMessage::Stats(event.clone()));
        }
        Ok(Some(event))
    }
    fn event(&self, kind: &str, index: u64, queue_ms: f64, muted: bool) -> TraceEvent {
        TraceEvent {
            kind: kind.into(),
            index,
            at_ms: self.started.elapsed().as_secs_f64() * 1000.0,
            delay_ms: self.delay_ms,
            queue_ms,
            muted,
        }
    }
}
fn peak(samples: &[f32]) -> f32 {
    samples
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(f32::abs)
        .fold(0.0, f32::max)
}
