//! Replay exact APM calls, not a guessed pairing of render/capture PCM files.
use anyhow::{bail, Context, Result};
use livecode_voice::aec::{json_line, write_audio, Processor, Settings, TraceEvent, BLOCK, RATE};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || args.iter().any(|arg| arg == "--help") {
        println!("Usage: aec_replay RECORDING_AEC_DIR NEW_OUTPUT_DIR [LIVECODE_AEC_DELAY_MS=50 LIVECODE_NS=off LIVECODE_AGC=off LIVECODE_AEC=off LIVECODE_AEC_TRANSPARENT=hmm]\nUses the recorded order and per-capture delay hints unless delay is overridden. A different reference must be recorded live; replay cannot invent it.");
        return Ok(());
    }
    replay(Path::new(&args[0]), Path::new(&args[1]), &args[2..])
}
fn replay(directory: &Path, destination: &Path, overrides: &[String]) -> Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_reader(File::open(directory.join("aec_manifest.json"))?)?;
    let completion: serde_json::Value = serde_json::from_reader(
        File::open(directory.join("aec_complete.json"))
            .context("recording is unfinished or incomplete; close the session first")?,
    )?;
    if completion["droppedEvents"].as_u64() != Some(0) {
        bail!("refusing an incomplete diagnostic trace (dropped events)");
    }
    if manifest["version"] != 1
        || manifest["sampleRate"] != RATE
        || manifest["blockSamples"] != BLOCK
    {
        bail!("unsupported diagnostic trace format");
    }
    let mut settings: Settings = serde_json::from_value(manifest["settings"].clone())?;
    let mut fixed_delay = None;
    for item in overrides {
        let (key, value) = item.split_once('=').context("override must be KEY=value")?;
        if ![
            "LIVECODE_AEC_DELAY_MS",
            "LIVECODE_NS",
            "LIVECODE_AGC",
            "LIVECODE_AEC",
            "LIVECODE_AEC_TRANSPARENT",
        ]
        .contains(&key)
        {
            bail!("unsupported replay override {key}; reference/timing changes require a new live recording");
        }
        settings.override_env(key, value)?;
        if key == "LIVECODE_AEC_DELAY_MS" {
            fixed_delay = Some(settings.delay_ms);
        }
    }
    settings.validate()?;
    let capture_count = completion["captureBlocks"]
        .as_u64()
        .context("missing capture count")?;
    let render_count = completion["renderBlocks"]
        .as_u64()
        .context("missing render count")?;
    for (name, count) in [
        ("user_raw.f32", capture_count),
        ("render_ref.f32", render_count),
    ] {
        if fs::metadata(directory.join(name))?.len() != count * BLOCK as u64 * 4 {
            bail!("{name} has a partial block or inconsistent length");
        }
    }
    fs::create_dir(destination).context("output directory must be new")?;
    let mut raw = BufReader::new(File::open(directory.join("user_raw.f32"))?);
    let mut reference = BufReader::new(File::open(directory.join("render_ref.f32"))?);
    let mut processed = BufWriter::new(File::create(destination.join("user_processed.pcm"))?);
    let mut wav = hound::WavWriter::create(
        destination.join("user_processed.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    let mut stats = BufWriter::new(File::create(destination.join("aec_stats.jsonl"))?);
    let mut apm = Processor::new(settings.clone(), None)?;
    let mut captures = 0;
    let mut renders = 0;
    let mut muted_blocks = 0;
    for line in BufReader::new(File::open(directory.join("aec_timing.jsonl"))?).lines() {
        let event: TraceEvent = serde_json::from_str(&line?)?;
        match event.kind.as_str() {
            "render" => {
                if event.index != renders {
                    bail!("missing or reordered render event");
                }
                apm.render(&read_block(&mut reference)?, event.queue_ms)?;
                renders += 1;
            }
            "capture" => {
                if event.index != captures {
                    bail!("missing or reordered capture event");
                }
                let input = read_block(&mut raw)?;
                let mut output = [0.0; BLOCK];
                if let Some(event) = apm.capture(
                    &input,
                    &mut output,
                    fixed_delay.unwrap_or(event.delay_ms),
                    event.muted,
                    0,
                )? {
                    json_line(&mut stats, &event)?;
                }
                if event.muted {
                    output.fill(0.0);
                    muted_blocks += 1;
                }
                write_audio(&mut processed, &output, false)?;
                for value in output {
                    wav.write_sample((value.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
                }
                captures += 1;
            }
            _ => bail!("unknown trace event {}", event.kind),
        }
    }
    if captures != capture_count || renders != render_count {
        bail!("trace counts do not match completion marker");
    }
    processed.flush()?;
    stats.flush()?;
    wav.finalize()?;
    let report = serde_json::json!({"settings":settings,"captureBlocks":captures,"renderBlocks":renders,"mutedBlocks":muted_blocks,"referenceDroppedSamples":completion["referenceDroppedSamples"],"exactInputAvailable":muted_blocks==0,"note":"Mute zeros private raw input; APM state after mute may differ. Reference/timing are preserved, not simulated."});
    serde_json::to_writer_pretty(File::create(destination.join("replay.json"))?, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
fn read_block(reader: &mut impl Read) -> Result<[f32; BLOCK]> {
    let mut bytes = [0; BLOCK * 4];
    reader.read_exact(&mut bytes)?;
    let mut samples = [0.0; BLOCK];
    for (sample, value) in samples.iter_mut().zip(bytes.chunks_exact(4)) {
        *sample = f32::from_le_bytes(value.try_into().unwrap());
        if !sample.is_finite() {
            bail!("non-finite recorded sample");
        }
    }
    Ok(samples)
}
