use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use opus::{Channels, Decoder};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use webrtc::api::media_engine::MIME_TYPE_OPUS;
use webrtc::track::track_remote::TrackRemote;

use crate::audio::{AudioHealth, AudioShared, PROCESSING_BLOCK_SAMPLES, PROCESSING_SAMPLE_RATE};
use crate::devices::{OpenOutput, OutputSink};

const OPUS_MAX_FRAME_SAMPLES: usize = 5_760;
const OPUS_DEFAULT_FRAME_SAMPLES: usize = 960;
// Gaps up to this many packets are concealed; longer ones are a new stream.
const MAX_CONCEALED_PACKETS: u16 = 5;

pub struct Playout {
    _output: OpenOutput,
    stop: watch::Sender<bool>,
    worker: Option<JoinHandle<()>>,
}

impl Playout {
    pub fn start(
        mut output: OpenOutput,
        tracks: watch::Receiver<Option<Arc<TrackRemote>>>,
        shared: AudioShared,
        health: AudioHealth,
    ) -> Result<Self> {
        let sample_rate = output.sample_rate;
        let channels = output.channels;
        let sink = output.take_sink();
        let (stop, stop_rx) = watch::channel(false);
        let worker = tokio::spawn(async move {
            if let Err(error) =
                run_playout(tracks, stop_rx, sink, sample_rate, channels, shared).await
            {
                eprintln!("playout pipeline stopped: {error:#}");
                health.report_failure("playout pipeline", format!("{error:#}"));
            }
        });

        Ok(Self {
            _output: output,
            stop,
            worker: Some(worker),
        })
    }

    pub async fn stop(&mut self) {
        let _ = self.stop.send(true);
        if let Some(worker) = self.worker.take() {
            if let Err(error) = worker.await {
                eprintln!("playout worker failed: {error}");
            }
        }
    }
}

impl Drop for Playout {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
    }
}

async fn run_playout(
    mut tracks: watch::Receiver<Option<Arc<TrackRemote>>>,
    mut stop: watch::Receiver<bool>,
    sink: OutputSink,
    output_rate: u32,
    output_channels: usize,
    shared: AudioShared,
) -> Result<()> {
    let mut current = tracks.borrow_and_update().clone();
    let mut pipeline = PlayoutPipeline::new(output_rate, output_channels, sink, shared)?;

    loop {
        if *stop.borrow() {
            return Ok(());
        }

        let Some(track) = current.clone() else {
            tokio::select! {
                changed = tracks.changed() => {
                    changed.context("remote audio track channel closed")?;
                    current = tracks.borrow_and_update().clone();
                }
                changed = stop.changed() => {
                    if changed.is_err() || *stop.borrow() {
                        return Ok(());
                    }
                }
            }
            continue;
        };

        pipeline.reset_stream()?;
        let codec = track.codec();
        if !codec
            .capability
            .mime_type
            .eq_ignore_ascii_case(MIME_TYPE_OPUS)
        {
            bail!(
                "unsupported remote audio codec: {}",
                codec.capability.mime_type
            );
        }

        // TrackRemote::read_rtp is not cancellation-safe. Keep one read future
        // alive across every select iteration instead of recreating it whenever
        // the stop channel is polled.
        let mut packet_read = Box::pin(track.read_rtp());
        loop {
            tokio::select! {
                packet = &mut packet_read => {
                    let (packet, _) = match packet {
                        Ok(packet) => packet,
                        Err(_) => {
                            current = None;
                            break;
                        }
                    };
                    packet_read = Box::pin(track.read_rtp());
                    if !packet.payload.is_empty() {
                        pipeline.receive(packet.header.sequence_number, &packet.payload)?;
                    }
                }
                changed = stop.changed() => {
                    if changed.is_err() || *stop.borrow() {
                        return Ok(());
                    }
                }
            }
        }
    }
}

struct PlayoutPipeline {
    decoder: Decoder,
    converter: OutputRateConverter,
    decoded: VecDeque<f32>,
    sink: OutputSink,
    output_channels: usize,
    shared: AudioShared,
    last_sequence: Option<u16>,
    frame_samples: usize,
}

impl PlayoutPipeline {
    fn new(
        output_rate: u32,
        output_channels: usize,
        sink: OutputSink,
        shared: AudioShared,
    ) -> Result<Self> {
        Ok(Self {
            decoder: new_decoder()?,
            converter: OutputRateConverter::new(output_rate)?,
            decoded: VecDeque::new(),
            sink,
            output_channels,
            shared,
            last_sequence: None,
            frame_samples: OPUS_DEFAULT_FRAME_SAMPLES,
        })
    }

    /// Starts decoding a new remote track with fresh codec state.
    fn reset_stream(&mut self) -> Result<()> {
        self.decoder = new_decoder()?;
        self.last_sequence = None;
        self.frame_samples = OPUS_DEFAULT_FRAME_SAMPLES;
        Ok(())
    }

    /// Decodes one RTP packet in sequence order. Late and duplicate packets are
    /// dropped; short gaps are concealed so a lost packet is not a hard click.
    fn receive(&mut self, sequence: u16, payload: &[u8]) -> Result<()> {
        let missing = match self.last_sequence {
            None => 0,
            Some(last) => {
                let step = sequence.wrapping_sub(last);
                // Half the sequence space behind is how RTP tells late from new.
                if step == 0 || step >= 0x8000 {
                    return Ok(());
                }
                step - 1
            }
        };
        self.last_sequence = Some(sequence);
        if (1..=MAX_CONCEALED_PACKETS).contains(&missing) {
            for _ in 1..missing {
                self.decode(&[], false)?;
            }
            // The next packet may carry in-band FEC for the one just before it.
            self.decode(payload, true)?;
        }
        self.decode(payload, false)
    }

    fn decode(&mut self, payload: &[u8], fec: bool) -> Result<()> {
        let mut decoded = [0.0_f32; OPUS_MAX_FRAME_SAMPLES];
        // Concealment and FEC regenerate exactly one frame of the stream's size.
        let output = if payload.is_empty() || fec {
            &mut decoded[..self.frame_samples]
        } else {
            &mut decoded[..]
        };
        let samples = self
            .decoder
            .decode_float(payload, output, fec)
            .context("Opus decoding failed")?;
        if !payload.is_empty() && !fec {
            self.frame_samples = samples;
        }
        self.decoded.extend(decoded[..samples].iter().copied());
        self.render()
    }

    fn render(&mut self) -> Result<()> {
        while self.decoded.len() >= PROCESSING_BLOCK_SAMPLES {
            let mut block = [0.0_f32; PROCESSING_BLOCK_SAMPLES];
            for sample in &mut block {
                *sample = self.decoded.pop_front().expect("block length checked");
            }
            self.shared.observe_speaker(&block);
            self.shared.render(&block, self.sink.delay_ms(), false)?;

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

fn new_decoder() -> Result<Decoder> {
    Decoder::new(PROCESSING_SAMPLE_RATE, Channels::Mono).context("could not create Opus decoder")
}

pub(crate) enum OutputRateConverter {
    Passthrough,
    Resampling(Box<Fft<f32>>),
}

impl OutputRateConverter {
    pub(crate) fn new(output_rate: u32) -> Result<Self> {
        if output_rate == PROCESSING_SAMPLE_RATE {
            return Ok(Self::Passthrough);
        }
        Fft::new(
            PROCESSING_SAMPLE_RATE as usize,
            output_rate as usize,
            PROCESSING_BLOCK_SAMPLES,
            1,
            FixedSync::Input,
        )
        .context("could not create playout resampler")
        .map(Box::new)
        .map(Self::Resampling)
    }

    pub(crate) fn process_block(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<()> {
        match self {
            Self::Passthrough => output.extend_from_slice(input),
            Self::Resampling(resampler) => {
                let needed = resampler.input_frames_next();
                if input.len() != needed {
                    bail!(
                        "playout resampler needs {needed} samples, received {}",
                        input.len()
                    );
                }
                let mut converted = vec![0.0_f32; resampler.output_frames_max()];
                let input_adapter = InterleavedSlice::new(input, 1, input.len())
                    .context("invalid playout resampler input buffer")?;
                let output_capacity = converted.len();
                let mut output_adapter =
                    InterleavedSlice::new_mut(&mut converted, 1, output_capacity)
                        .context("invalid playout resampler output buffer")?;
                let (_, produced) = resampler
                    .process_into_buffer(&input_adapter, &mut output_adapter, None)
                    .context("playout resampling failed")?;
                output.extend_from_slice(&converted[..produced]);
            }
        }
        Ok(())
    }
}

pub(crate) fn interleave_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    let mut interleaved = Vec::with_capacity(samples.len() * channels);
    for sample in samples {
        interleaved.extend(std::iter::repeat_n(*sample, channels));
    }
    interleaved
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use opus::{Application, Channels, Encoder};

    use crate::audio::AudioShared;
    use crate::devices::playout_queue;

    use super::{interleave_mono, OutputRateConverter, PlayoutPipeline, OPUS_MAX_FRAME_SAMPLES};

    #[test]
    fn decodes_an_opus_frame_to_mono_pcm() {
        let input = vec![0.25_f32; 960];
        let mut packet = [0_u8; 1_275];
        let mut encoder = Encoder::new(48_000, Channels::Mono, Application::Voip).unwrap();
        let encoded = encoder.encode_float(&input, &mut packet).unwrap();
        let mut decoder = opus::Decoder::new(48_000, Channels::Mono).unwrap();
        let mut output = [0.0_f32; OPUS_MAX_FRAME_SAMPLES];
        let decoded = decoder
            .decode_float(&packet[..encoded], &mut output, false)
            .unwrap();
        assert_eq!(decoded, 960);
        assert!(output[..decoded].iter().all(|sample| sample.is_finite()));
    }

    fn encode_tone(encoder: &mut Encoder, start: usize) -> Vec<u8> {
        let input = (start..start + 960)
            .map(|index| (TAU * 440.0 * index as f32 / 48_000.0).sin() * 0.25)
            .collect::<Vec<_>>();
        let mut packet = [0_u8; 1_275];
        let encoded = encoder.encode_float(&input, &mut packet).unwrap();
        packet[..encoded].to_vec()
    }

    #[test]
    fn processes_opus_through_render_resampling_and_bounded_output() {
        let mut encoder = Encoder::new(48_000, Channels::Mono, Application::Voip).unwrap();
        let packet = encode_tone(&mut encoder, 0);

        let (sink, mut source) = playout_queue(44_100, 2);
        let shared = AudioShared::new().unwrap();
        let mut pipeline = PlayoutPipeline::new(44_100, 2, sink, shared.clone()).unwrap();
        pipeline.receive(7, &packet).unwrap();

        let (_, speaker_peak) = shared.take_levels();
        assert!(speaker_peak > 0.0);
        // 60 ms of priming, then 20 ms of decoded audio.
        let mut output = vec![0.0; 2 * (2_646 + 882)];
        source.fill(&mut output, false);
        assert!(output.iter().all(|sample| sample.is_finite()));
        assert!(output[..2 * 2_646].iter().all(|sample| *sample == 0.0));
        assert!(output[2 * 2_646..]
            .iter()
            .any(|sample| sample.abs() > 0.001));
        assert!(output.chunks_exact(2).all(|frame| frame[0] == frame[1]));
    }

    #[test]
    fn conceals_lost_packets_and_drops_late_ones() {
        let mut encoder = Encoder::new(48_000, Channels::Mono, Application::Voip).unwrap();
        let packets = (0..4)
            .map(|index| encode_tone(&mut encoder, index * 960))
            .collect::<Vec<_>>();

        let (sink, mut source) = playout_queue(48_000, 1);
        let mut pipeline =
            PlayoutPipeline::new(48_000, 1, sink, AudioShared::new().unwrap()).unwrap();
        pipeline.receive(u16::MAX, &packets[0]).unwrap();
        // The sequence wraps; packets 0 and 1 are lost and must be regenerated.
        pipeline.receive(2, &packets[3]).unwrap();
        // A late packet and a duplicate add nothing.
        pipeline.receive(1, &packets[2]).unwrap();
        pipeline.receive(2, &packets[3]).unwrap();

        // 60 ms of priming plus four 20 ms frames.
        let queued = 2_880 + 4 * 960;
        let mut output = vec![0.0; queued + 960];
        source.fill(&mut output, false);
        let last_audible = output
            .iter()
            .rposition(|sample| sample.abs() > 1e-4)
            .unwrap();
        assert!((queued - 48..queued).contains(&last_audible));
    }

    #[test]
    fn resamples_ten_milliseconds_to_device_rate() {
        let mut converter = OutputRateConverter::new(44_100).unwrap();
        let mut output = Vec::new();
        converter
            .process_block(&vec![0.25; 480], &mut output)
            .unwrap();
        assert_eq!(output.len(), 441);
    }

    #[test]
    fn interleaves_mono_for_each_output_channel() {
        assert_eq!(
            interleave_mono(&[0.25, -0.5], 2),
            vec![0.25, 0.25, -0.5, -0.5]
        );
    }
}
