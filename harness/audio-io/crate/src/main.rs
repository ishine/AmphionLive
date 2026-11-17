mod audio;
mod capture;
mod clip;
mod devices;
mod ipc;
mod peer;
mod playout;
mod raw;
mod recording;
mod virtual_io;

use std::path::Path;

use anyhow::{bail, Context, Result};
use audio::{configured_aec_delay_ms, AudioHealth, AudioShared};
use capture::{Capture, CaptureOptions, ReferenceCapture};
use devices::{list_devices, open_input, open_output, DeviceKind};
use ipc::{read_request, write_outbound, Outbound, Response};
use peer::Peer;
use playout::Playout;
use raw::{RawCapture, RawCaptureOptions, RawPlayout};
use recording::{epoch_ms, LiveRecording};
use tokio::sync::mpsc;
use virtual_io::VirtualIo;

const PROTOCOL_VERSION: u32 = 3;
const PCM_SAMPLE_RATE: u32 = 24_000;

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [command, input, output] = args.as_slice() {
        if command == "encode-flac" {
            return clip::encode_flac(Path::new(input), Path::new(output));
        }
    }

    eprintln!("[livecode:audio] sidecar started");
    let mut reader = tokio::io::stdin();
    let (outbound_tx, mut outbound_rx) = mpsc::unbounded_channel();
    let writer_task = tokio::spawn(async move {
        let mut writer = tokio::io::stdout();
        while let Some(outbound) = outbound_rx.recv().await {
            write_outbound(&mut writer, &outbound).await?;
        }
        Ok::<(), anyhow::Error>(())
    });
    let mut hello_received = false;
    let mut peer: Option<Peer> = None;
    let shared_audio = AudioShared::new()?;
    let mut capture: Option<Capture> = None;
    let mut playout: Option<Playout> = None;
    let mut raw_capture: Option<RawCapture> = None;
    let mut raw_playout: Option<RawPlayout> = None;
    let mut audio_health: Option<AudioHealth> = None;
    let mut virtual_io: Option<VirtualIo> = None;

    while let Some(request) = read_request(&mut reader).await? {
        let id = request.id;
        let should_exit = request.command == "close"
            || (request.command == "hello" && request.protocol != Some(PROTOCOL_VERSION));
        let outcome = async {
            match request.command.as_str() {
                "hello" if request.protocol == Some(PROTOCOL_VERSION) => {
                    hello_received = true;
                    eprintln!("[livecode:audio] protocol handshake complete");
                    Ok(Response::default())
                }
                "hello" => bail!("unsupported protocol version; expected {PROTOCOL_VERSION}"),
                _ if !hello_received => bail!("hello must be sent first"),
                "offer" => {
                    if peer.is_none() {
                        peer = Some(Peer::new(outbound_tx.clone()).await?);
                    }
                    let peer = peer.as_ref().context("peer was just created")?;
                    peer.create_offer().await.map(|sdp| Response {
                        sdp: Some(sdp),
                        ..Response::default()
                    })
                }
                "applyAnswer" => {
                    let peer = peer.as_ref().context("offer must be sent first")?;
                    let sdp = request.sdp.context("applyAnswer requires sdp")?;
                    peer.apply_answer(sdp).await?;
                    Ok(Response::default())
                }
                "sendData" => {
                    let message = request.message.context("sendData requires message")?;
                    if let Some(raw) = raw_playout.as_ref() {
                        if message.get("type").and_then(|value| value.as_str())
                            == Some("audio.play")
                        {
                            let audio = message
                                .get("audio")
                                .and_then(|value| value.as_str())
                                .context("audio.play requires audio")?;
                            // A malformed chunk is dropped; it must not end the session.
                            if let Err(error) = raw.push_base64(audio) {
                                eprintln!("[livecode:audio] dropped raw audio chunk: {error:#}");
                            }
                        } else {
                            bail!("raw audio mode only accepts audio.play messages");
                        }
                    } else {
                        let peer = peer.as_ref().context("offer must be sent first")?;
                        peer.send_data(message).await?;
                    }
                    Ok(Response::default())
                }
                "listDevices" => {
                    let kind = request
                        .kind
                        .as_deref()
                        .context("listDevices requires kind")?;
                    let devices = list_devices(DeviceKind::parse(kind)?)?;
                    Ok(Response {
                        devices: Some(devices),
                        ..Response::default()
                    })
                }
                "openDevices" => {
                    if let Some(mut active) = raw_playout.take() {
                        active.stop().await;
                    }
                    drop(raw_capture.take());
                    if let Some(mut active) = playout.take() {
                        active.stop().await;
                    }
                    drop(capture.take());
                    drop(virtual_io.take());
                    audio_health = None;
                    let diagnostics = if request.virtual_devices == Some(true) { None } else { diagnostic_dir(request.record_dir.as_deref()) };
                    shared_audio.reset(diagnostics.as_deref())?;

                    let peer = peer.as_ref().context("offer must be sent first")?;
                    let sender = peer.audio_send_handle().await?;
                    let health = AudioHealth::default();
                    let mut reply = Response::default();
                    let mut live_recording = None;
                    let (opened_input, mut opened_output, processing) = if request.virtual_devices
                        == Some(true)
                    {
                        let (io, input, output) = VirtualIo::start(
                            request.record_dir.as_deref().map(Path::new),
                            shared_audio.clone(),
                            health.clone(),
                            outbound_tx.clone(),
                        )?;
                        reply.clock_epoch_ms = Some(io.epoch_ms);
                        virtual_io = Some(io);
                        // Injected speech is clean; record exactly what is sent.
                        (input, output, false)
                    } else {
                        let input = open_input(
                            request.input_device_id.as_deref(),
                            shared_audio.clone(),
                            health.clone(),
                        )?;
                        let mut output = open_output(
                            request.output_device_id.as_deref(),
                            shared_audio.clone(),
                            health.clone(),
                            request.record_dir.is_some(),
                        )?;
                        if let (Some(dir), Some(tap)) =
                            (request.record_dir.as_deref(), output.take_tap())
                        {
                            // Played audio is heard about one playout-plus-capture
                            // latency after it is queued: the AEC delay.
                            let delay_ms = usize::try_from(configured_aec_delay_ms()?)?;
                            live_recording = Some(LiveRecording::new(
                                Path::new(dir),
                                tap,
                                output.sample_rate,
                                delay_ms,
                                outbound_tx.clone(),
                            )?);
                            reply.clock_epoch_ms = Some(epoch_ms()?);
                        }
                        (input, output, true)
                    };
                    eprintln!(
                        "[livecode:audio] devices opened (input {} Hz, output {} Hz{})",
                        opened_input.sample_rate,
                        opened_output.sample_rate,
                        if processing { "" } else { ", virtual" }
                    );

                    let reference = opened_output.take_reference().map(|tap| ReferenceCapture::new(tap, opened_output.sample_rate)).transpose()?;
                    let new_playout = Playout::start(
                        opened_output,
                        peer.audio_receive_handle(),
                        shared_audio.clone(),
                        health.clone(),
                    )?;
                    let new_capture = Capture::start(
                        opened_input,
                        sender,
                        shared_audio.clone(),
                        health.clone(),
                        tokio::runtime::Handle::current(),
                        CaptureOptions {
                            processing,
                            recording: live_recording,
                            reference,
                            events: outbound_tx.clone(),
                        },
                    )?;
                    playout = Some(new_playout);
                    capture = Some(new_capture);
                    audio_health = Some(health);
                    Ok(reply)
                }
                "injectAudio" => {
                    let io = virtual_io
                        .as_ref()
                        .context("injectAudio requires virtual devices")?;
                    let path = request
                        .path
                        .as_deref()
                        .context("injectAudio requires path")?;
                    let (start, end) = io.inject_wav(Path::new(path))?;
                    Ok(Response {
                        start: Some(start),
                        end: Some(end),
                        ..Response::default()
                    })
                }
                "openRawDevices" => {
                    if let Some(mut active) = playout.take() {
                        active.stop().await;
                    }
                    drop(capture.take());
                    if let Some(mut active) = raw_playout.take() {
                        active.stop().await;
                    }
                    drop(raw_capture.take());
                    drop(virtual_io.take());
                    audio_health = None;
                    let diagnostics = if request.virtual_devices == Some(true) { None } else { diagnostic_dir(request.record_dir.as_deref()) };
                    shared_audio.reset(diagnostics.as_deref())?;
                    let health = AudioHealth::default();
                    let mut reply = Response::default();
                    let (opened_input, mut opened_output, processing) = if request.virtual_devices
                        == Some(true)
                    {
                        // The same virtual clock as openDevices: injected speech in, played
                        // speech out in real time, both tracks recorded on one timeline.
                        let (io, input, output) = VirtualIo::start(
                            request.record_dir.as_deref().map(Path::new),
                            shared_audio.clone(),
                            health.clone(),
                            outbound_tx.clone(),
                        )?;
                        reply.clock_epoch_ms = Some(io.epoch_ms);
                        virtual_io = Some(io);
                        // Injected speech is clean; send exactly what is injected, as openDevices does.
                        (input, output, false)
                    } else {
                        let input = open_input(
                            request.input_device_id.as_deref(),
                            shared_audio.clone(),
                            health.clone(),
                        )?;
                        let output = open_output(
                            request.output_device_id.as_deref(),
                            shared_audio.clone(),
                            health.clone(),
                            request.record_dir.is_some(),
                        )?;
                        (input, output, true)
                    };
                    let recording = if let (Some(dir), Some(tap)) = (request.record_dir.as_deref(), opened_output.take_tap()) {
                        reply.clock_epoch_ms = Some(epoch_ms()?);
                        Some(LiveRecording::new(Path::new(dir), tap, opened_output.sample_rate, configured_aec_delay_ms()? as usize, outbound_tx.clone())?)
                    } else { None };
                    let reference = opened_output.take_reference().map(|tap| ReferenceCapture::new(tap, opened_output.sample_rate)).transpose()?;
                    eprintln!(
                        "[livecode:audio] raw devices opened (input {} Hz, output {} Hz, {} channels{})",
                        opened_input.sample_rate,
                        opened_output.sample_rate,
                        opened_output.channels,
                        if virtual_io.is_some() { ", virtual" } else { "" }
                    );
                    raw_playout = Some(RawPlayout::start(
                        opened_output,
                        shared_audio.clone(),
                        health.clone(),
                        request.output_sample_rate.unwrap_or(PCM_SAMPLE_RATE),
                    )?);
                    raw_capture = Some(RawCapture::start(
                        opened_input,
                        outbound_tx.clone(),
                        shared_audio.clone(),
                        health.clone(),
                        RawCaptureOptions {
                            pcm_sample_rate: request.input_sample_rate.unwrap_or(PCM_SAMPLE_RATE),
                            recording,
                            reference,
                            processing,
                        },
                    )?);
                    audio_health = Some(health);
                    Ok(reply)
                }
                "setAudioControls" => {
                    let microphone_muted = request
                        .microphone_muted
                        .context("setAudioControls requires microphoneMuted")?;
                    let speaker_suppressed = request
                        .speaker_suppressed
                        .context("setAudioControls requires speakerSuppressed")?;
                    shared_audio.set_controls(microphone_muted, speaker_suppressed);
                    eprintln!(
                        "[livecode:audio] controls updated (microphone muted: \
                         {microphone_muted}, speaker suppressed: {speaker_suppressed})"
                    );
                    Ok(Response::default())
                }
                "inspectLevels" => {
                    if let Some(failure) = audio_health.as_ref().and_then(AudioHealth::failure) {
                        bail!("audio pipeline failed: {failure}");
                    }
                    let (microphone_peak, speaker_peak) = shared_audio.take_levels();
                    Ok(Response {
                        microphone_peak: Some(microphone_peak),
                        speaker_peak: Some(speaker_peak),
                        ..Response::default()
                    })
                }
                "close" => {
                    eprintln!("[livecode:audio] closing audio session");
                    if let Some(mut active) = playout.take() {
                        active.stop().await;
                    }
                    drop(capture.take());
                    if let Some(mut active) = raw_playout.take() {
                        active.stop().await;
                    }
                    drop(raw_capture.take());
                    drop(virtual_io.take());
                    audio_health = None;
                    if let Some(peer) = peer.take() {
                        peer.close().await?;
                    }
                    shared_audio.reset(None)?;
                    eprintln!("[livecode:audio] audio session closed");
                    Ok(Response::default())
                }
                command => bail!("unsupported request type: {command}"),
            }
        }
        .await;

        let response = match outcome {
            Ok(reply) => Response { id, ..reply },
            Err(error) => Response {
                id,
                error: Some(format!("{error:#}")),
                ..Response::default()
            },
        };
        outbound_tx
            .send(Outbound::Response(response))
            .map_err(|_| anyhow::anyhow!("audio IPC writer stopped"))?;
        if should_exit {
            break;
        }
    }

    // stdin EOF must also join producers and flush diagnostics before waiting
    // for the writer; capture workers own clones of outbound_tx.
    if let Some(mut active) = playout.take() {
        active.stop().await;
    }
    if let Some(mut active) = raw_playout.take() {
        active.stop().await;
    }
    drop(capture.take());
    drop(raw_capture.take());
    drop(virtual_io.take());
    if let Some(peer) = peer.take() {
        peer.close().await?;
    }
    shared_audio.reset(None)?;
    drop(outbound_tx);
    writer_task
        .await
        .context("audio IPC writer task failed")??;
    eprintln!("[livecode:audio] sidecar stopped");
    Ok(())
}

/// An explicit directory survives host cleanup of ordinary raw session tracks.
fn diagnostic_dir(record_dir: Option<&str>) -> Option<std::path::PathBuf> {
    std::env::var_os("LIVECODE_AEC_DIAGNOSTICS_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| record_dir.map(|dir| Path::new(dir).join("aec")))
}
