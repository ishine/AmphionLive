use std::env;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};
use livecode_voice::aec::{AecStats, Processor, Settings};
use std::path::Path;

pub const PROCESSING_SAMPLE_RATE: u32 = 48_000;
pub const PROCESSING_BLOCK_SAMPLES: usize = 480;

const AEC_DELAY_ENV: &str = "LIVECODE_AEC_DELAY_MS";
const DEFAULT_AEC_DELAY_MS: i32 = 50;
const MAX_AEC_DELAY_MS: i32 = 500;

#[derive(Clone, Default)]
pub struct AudioHealth {
    failure: Arc<Mutex<Option<String>>>,
}

impl AudioHealth {
    pub fn report_failure(&self, component: &str, error: impl std::fmt::Display) {
        let Ok(mut failure) = self.failure.lock() else {
            return;
        };
        if failure.is_none() {
            *failure = Some(format!("{component}: {error}"));
        }
    }

    pub fn failure(&self) -> Option<String> {
        match self.failure.lock() {
            Ok(failure) => failure.clone(),
            Err(_) => Some("audio health lock is poisoned".to_owned()),
        }
    }
}

#[derive(Clone)]
pub struct AudioShared {
    pub processor: Arc<Mutex<Processor>>,
    pub settings: Settings,
    pub input_latency_us: Arc<AtomicU64>,
    pub output_latency_us: Arc<AtomicU64>,
    render_wait_us: Arc<AtomicU64>,
    echo_delay: Arc<Mutex<EchoDelay>>,
    pub reference_dropped: Arc<AtomicU64>,
    microphone_muted: Arc<AtomicBool>,
    speaker_suppressed: Arc<AtomicBool>,
    microphone_peak: Arc<AtomicU32>,
    speaker_peak: Arc<AtomicU32>,
}

impl AudioShared {
    pub fn new() -> Result<Self> {
        Self::with_settings(Settings::from_env()?)
    }

    pub(crate) fn with_settings(settings: Settings) -> Result<Self> {
        let processor = Processor::new(settings.clone(), None)?;
        Ok(Self {
            processor: Arc::new(Mutex::new(processor)),
            settings: settings.clone(),
            input_latency_us: Arc::new(AtomicU64::new(u64::MAX)),
            output_latency_us: Arc::new(AtomicU64::new(u64::MAX)),
            render_wait_us: Arc::new(AtomicU64::new(0)),
            echo_delay: Arc::new(Mutex::new(EchoDelay::new(settings.delay_ms))),
            reference_dropped: Arc::new(AtomicU64::new(0)),
            microphone_muted: Arc::new(AtomicBool::new(false)),
            speaker_suppressed: Arc::new(AtomicBool::new(false)),
            microphone_peak: Arc::new(AtomicU32::new(0.0_f32.to_bits())),
            speaker_peak: Arc::new(AtomicU32::new(0.0_f32.to_bits())),
        })
    }

    /// A fresh APM and trace for each device session; no state leaks across reopen.
    pub fn reset(&self, directory: Option<&Path>) -> Result<()> {
        *self
            .processor
            .lock()
            .map_err(|_| anyhow::anyhow!("audio processor lock is poisoned"))? =
            Processor::new(self.settings.clone(), directory)?;
        self.reference_dropped.store(0, Ordering::Relaxed);
        self.render_wait_us.store(0, Ordering::Relaxed);
        *self
            .echo_delay
            .lock()
            .map_err(|_| anyhow::anyhow!("echo delay lock poisoned"))? =
            EchoDelay::new(self.settings.delay_ms);
        self.input_latency_us.store(u64::MAX, Ordering::Relaxed);
        self.output_latency_us.store(u64::MAX, Ordering::Relaxed);
        Ok(())
    }

    pub fn render(
        &self,
        block: &[f32; PROCESSING_BLOCK_SAMPLES],
        queue_ms: f64,
        callback: bool,
    ) -> Result<()> {
        if (self.settings.reference == "callback") != callback {
            return Ok(());
        }
        self.processor
            .lock()
            .map_err(|_| anyhow::anyhow!("audio processor lock is poisoned"))?
            .render(block, queue_ms)
    }

    pub fn capture(
        &self,
        raw: &[f32; PROCESSING_BLOCK_SAMPLES],
        output: &mut [f32; PROCESSING_BLOCK_SAMPLES],
        backlog_ms: f64,
    ) -> Result<Option<AecStats>> {
        let input = self.input_latency_us.load(Ordering::Relaxed);
        let output_latency = self.output_latency_us.load(Ordering::Relaxed);
        let delay = if self.settings.delay_mode == "measured"
            && input != u64::MAX
            && output_latency != u64::MAX
        {
            let queue_ms = if self.settings.reference == "queued" {
                self.render_wait_us.load(Ordering::Relaxed) as f64 / 1000.0
            } else {
                0.0
            };
            self.echo_delay
                .lock()
                .map_err(|_| anyhow::anyhow!("echo delay lock poisoned"))?
                .update((input + output_latency) as f64 / 1000.0 + backlog_ms + queue_ms)
        } else {
            self.settings.delay_ms
        };
        self.processor
            .lock()
            .map_err(|_| anyhow::anyhow!("audio processor lock is poisoned"))?
            .capture(
                raw,
                output,
                delay,
                self.microphone_muted(),
                self.reference_dropped.load(Ordering::Relaxed),
            )
    }

    pub fn record_render_wait(&self, wait: std::time::Duration) {
        self.render_wait_us
            .store(wait.as_micros().min(500_000) as u64, Ordering::Relaxed);
    }

    pub fn set_controls(&self, microphone_muted: bool, speaker_suppressed: bool) {
        self.microphone_muted
            .store(microphone_muted, Ordering::Relaxed);
        self.speaker_suppressed
            .store(speaker_suppressed, Ordering::Relaxed);
    }

    pub fn microphone_muted(&self) -> bool {
        self.microphone_muted.load(Ordering::Relaxed)
    }

    pub fn speaker_suppressed(&self) -> bool {
        self.speaker_suppressed.load(Ordering::Relaxed)
    }

    pub fn observe_microphone(&self, samples: &[f32]) {
        observe_peak(&self.microphone_peak, samples);
    }

    pub fn observe_speaker(&self, samples: &[f32]) {
        observe_peak(&self.speaker_peak, samples);
    }

    pub fn take_levels(&self) -> (f32, f32) {
        (
            f32::from_bits(
                self.microphone_peak
                    .swap(0.0_f32.to_bits(), Ordering::Relaxed),
            ),
            f32::from_bits(self.speaker_peak.swap(0.0_f32.to_bits(), Ordering::Relaxed)),
        )
    }
}

// Preserve the existing 0.02 smoothing and 5 ms hysteresis of measured delay.
struct EchoDelay {
    smoothed: Option<f64>,
    applied: i32,
}
impl EchoDelay {
    fn new(delay: i32) -> Self {
        Self {
            smoothed: None,
            applied: delay,
        }
    }
    fn update(&mut self, measured: f64) -> i32 {
        let measured = measured.clamp(0.0, 500.0);
        let smoothed = self
            .smoothed
            .map_or(measured, |previous| previous + 0.02 * (measured - previous));
        self.smoothed = Some(smoothed);
        let delay = smoothed.round() as i32;
        if (delay - self.applied).abs() >= 5 {
            self.applied = delay;
        }
        self.applied
    }
}

pub fn configured_aec_delay_ms() -> Result<i32> {
    let value = match env::var(AEC_DELAY_ENV) {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => return Ok(DEFAULT_AEC_DELAY_MS),
        Err(error) => return Err(error).context("LIVECODE_AEC_DELAY_MS is not valid Unicode"),
    };
    let delay = value
        .parse::<i32>()
        .with_context(|| format!("{AEC_DELAY_ENV} must be an integer from 0 to 500"))?;
    if !(0..=MAX_AEC_DELAY_MS).contains(&delay) {
        bail!("{AEC_DELAY_ENV} must be between 0 and {MAX_AEC_DELAY_MS} milliseconds");
    }
    Ok(delay)
}

fn observe_peak(destination: &AtomicU32, samples: &[f32]) {
    let peak = samples
        .iter()
        .copied()
        .filter(|sample| sample.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max)
        .clamp(0.0, 1.0);
    destination.fetch_max(peak.to_bits(), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::{AudioHealth, AudioShared};

    #[test]
    fn health_retains_the_first_pipeline_failure() {
        let health = AudioHealth::default();
        health.report_failure("capture pipeline", "device removed");
        health.report_failure("output stream", "device removed");
        assert_eq!(
            health.failure().as_deref(),
            Some("capture pipeline: device removed")
        );
    }

    #[test]
    fn controls_and_peak_windows_are_shared() {
        let state = AudioShared::new().unwrap();
        let clone = state.clone();

        clone.set_controls(true, true);
        assert!(state.microphone_muted());
        assert!(state.speaker_suppressed());

        clone.observe_microphone(&[-0.25, 0.8, f32::NAN]);
        clone.observe_speaker(&[1.5]);
        assert_eq!(state.take_levels(), (0.8, 1.0));
        assert_eq!(state.take_levels(), (0.0, 0.0));
    }
    #[test]
    fn queued_delay_keeps_queue_and_smoothing_but_callback_reference_excludes_it() {
        use livecode_voice::aec::Settings;
        use std::{sync::atomic::Ordering, time::Duration};
        for (reference, expected) in [("queued", 105), ("callback", 45)] {
            let state = AudioShared::with_settings(Settings {
                reference: reference.into(),
                ..Settings::default()
            })
            .unwrap();
            state.input_latency_us.store(10_000, Ordering::Relaxed);
            state.output_latency_us.store(20_000, Ordering::Relaxed);
            state.record_render_wait(Duration::from_millis(60));
            let mut output = [0.0; 480];
            state.capture(&[0.0; 480], &mut output, 15.0).unwrap();
            assert_eq!(state.processor.lock().unwrap().delay_ms, expected);
            state.record_render_wait(Duration::from_millis(200));
            state.capture(&[0.0; 480], &mut output, 15.0).unwrap();
            assert_eq!(state.processor.lock().unwrap().delay_ms, expected);
        }
    }

    #[test]
    fn measured_delay_requires_valid_timestamps_and_is_bounded() {
        use livecode_voice::aec::Settings;
        use std::sync::atomic::Ordering;
        let shared = AudioShared::with_settings(Settings {
            reference: "callback".into(),
            delay_mode: "measured".into(),
            ..Settings::default()
        })
        .unwrap();
        let mut out = [0.0; 480];
        shared.capture(&[0.0; 480], &mut out, 20.0).unwrap();
        assert_eq!(shared.processor.lock().unwrap().delay_ms, 50);
        shared.input_latency_us.store(12_000, Ordering::Relaxed);
        shared.output_latency_us.store(18_000, Ordering::Relaxed);
        shared.capture(&[0.0; 480], &mut out, 20.0).unwrap();
        assert_eq!(shared.processor.lock().unwrap().delay_ms, 50);
        for _ in 0..400 {
            shared.capture(&[0.0; 480], &mut out, 0.0).unwrap();
        }
        assert!((30..=34).contains(&shared.processor.lock().unwrap().delay_ms));
        for _ in 0..400 {
            shared.capture(&[0.0; 480], &mut out, 1000.0).unwrap();
        }
        assert!((496..=500).contains(&shared.processor.lock().unwrap().delay_ms));
    }
}
