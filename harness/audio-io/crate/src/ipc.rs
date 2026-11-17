use std::io::ErrorKind;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::devices::AudioDevice;

const MAX_MESSAGE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Deserialize)]
pub struct Request {
    pub id: u64,
    #[serde(rename = "type")]
    pub command: String,
    pub protocol: Option<u32>,
    pub sdp: Option<String>,
    pub message: Option<serde_json::Value>,
    pub kind: Option<String>,
    #[serde(rename = "inputDeviceId")]
    pub input_device_id: Option<String>,
    #[serde(rename = "outputDeviceId")]
    pub output_device_id: Option<String>,
    #[serde(rename = "inputSampleRate")]
    pub input_sample_rate: Option<u32>,
    #[serde(rename = "outputSampleRate")]
    pub output_sample_rate: Option<u32>,
    #[serde(rename = "microphoneMuted")]
    pub microphone_muted: Option<bool>,
    #[serde(rename = "speakerSuppressed")]
    pub speaker_suppressed: Option<bool>,
    /// `openDevices`, `openRawDevices`: run on the virtual clock instead of real devices.
    #[serde(rename = "virtual")]
    pub virtual_devices: Option<bool>,
    /// `openDevices`: where to record both tracks.
    #[serde(rename = "recordDir")]
    pub record_dir: Option<String>,
    /// `injectAudio`: the WAV file to play into capture.
    pub path: Option<String>,
}

#[derive(Default, Serialize)]
pub struct Response {
    pub id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sdp: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub devices: Option<Vec<AudioDevice>>,
    #[serde(rename = "microphonePeak", skip_serializing_if = "Option::is_none")]
    pub microphone_peak: Option<f32>,
    #[serde(rename = "speakerPeak", skip_serializing_if = "Option::is_none")]
    pub speaker_peak: Option<f32>,
    #[serde(rename = "clockEpochMs", skip_serializing_if = "Option::is_none")]
    pub clock_epoch_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type")]
pub enum TransportEvent {
    #[serde(rename = "transportState")]
    State { state: &'static str },
    #[serde(rename = "transportData")]
    Data { message: serde_json::Value },
    #[serde(rename = "transportError")]
    Error { message: String },
}

/// Audio events on the virtual clock; times are session seconds.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type")]
pub enum AudioEvent {
    #[serde(rename = "audio.aecStats")]
    AecStats {
        #[serde(flatten)]
        stats: livecode_voice::aec::AecStats,
    },
    #[serde(rename = "playback")]
    Playback {
        state: &'static str,
        at: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        truncated: Option<bool>,
    },
}

pub enum Outbound {
    Response(Response),
    Transport(TransportEvent),
    Audio(AudioEvent),
}

pub async fn read_request<R>(reader: &mut R) -> Result<Option<Request>>
where
    R: AsyncRead + Unpin,
{
    let mut header = [0_u8; 4];
    match reader.read_exact(&mut header[..1]).await {
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(error) => return Err(error).context("could not read IPC request header"),
    }
    reader
        .read_exact(&mut header[1..])
        .await
        .context("incomplete IPC request header")?;

    let length = u32::from_be_bytes(header) as usize;
    if length > MAX_MESSAGE_BYTES {
        bail!("IPC request exceeds {MAX_MESSAGE_BYTES} bytes");
    }

    let mut body = vec![0_u8; length];
    reader
        .read_exact(&mut body)
        .await
        .context("incomplete IPC request body")?;
    serde_json::from_slice(&body)
        .context("invalid IPC request")
        .map(Some)
}

pub async fn write_outbound<W>(writer: &mut W, outbound: &Outbound) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    match outbound {
        Outbound::Response(response) => write_message(writer, response).await,
        Outbound::Transport(event) => write_message(writer, event).await,
        Outbound::Audio(event) => write_message(writer, event).await,
    }
}

pub async fn write_message<W, T>(writer: &mut W, message: &T) -> Result<()>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let body = serde_json::to_vec(message).context("could not serialize IPC message")?;
    if body.len() > MAX_MESSAGE_BYTES {
        bail!("IPC message exceeds {MAX_MESSAGE_BYTES} bytes");
    }

    writer
        .write_all(&(body.len() as u32).to_be_bytes())
        .await
        .context("could not write IPC message header")?;
    writer
        .write_all(&body)
        .await
        .context("could not write IPC message body")?;
    writer.flush().await.context("could not flush IPC message")
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokio::io::{duplex, AsyncReadExt, AsyncWriteExt};

    use super::{
        read_request, write_message, write_outbound, Outbound, Request, Response, TransportEvent,
    };

    #[tokio::test]
    async fn reads_length_prefixed_request() {
        let (mut writer, mut reader) = duplex(128);
        let body = br#"{"id":7,"type":"hello","protocol":1}"#;
        writer
            .write_all(&(body.len() as u32).to_be_bytes())
            .await
            .unwrap();
        writer.write_all(body).await.unwrap();
        drop(writer);

        let request = read_request(&mut reader).await.unwrap().unwrap();
        assert_eq!(request.id, 7);
        assert_eq!(request.command, "hello");
        assert_eq!(request.protocol, Some(1));
        assert!(read_request(&mut reader).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn writes_length_prefixed_response() {
        let (mut writer, mut reader) = duplex(128);
        write_message(
            &mut writer,
            &Response {
                id: 11,
                ..Response::default()
            },
        )
        .await
        .unwrap();
        drop(writer);

        let length = reader.read_u32().await.unwrap() as usize;
        let mut body = vec![0_u8; length];
        reader.read_exact(&mut body).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            json!({"id": 11})
        );
    }

    #[tokio::test]
    async fn writes_unsolicited_transport_data() {
        let (mut writer, mut reader) = duplex(256);
        write_outbound(
            &mut writer,
            &Outbound::Transport(TransportEvent::Data {
                message: json!({"type": "turn.done"}),
            }),
        )
        .await
        .unwrap();
        drop(writer);

        let length = reader.read_u32().await.unwrap() as usize;
        let mut body = vec![0_u8; length];
        reader.read_exact(&mut body).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            json!({"type": "transportData", "message": {"type": "turn.done"}})
        );
    }

    #[test]
    fn request_schema_accepts_realtime_data_and_ignores_other_fields() {
        let request: Request = serde_json::from_value(json!({
            "id": 3,
            "type": "sendData",
            "message": {"type": "session.context.append"},
            "inputDeviceId": "default"
        }))
        .unwrap();
        assert_eq!(request.id, 3);
        assert_eq!(request.command, "sendData");
        assert_eq!(
            request.message,
            Some(json!({"type": "session.context.append"}))
        );
        assert_eq!(request.input_device_id.as_deref(), Some("default"));
        assert!(request.output_device_id.is_none());
    }
    #[test]
    fn aec_stats_have_a_distinct_type_and_unavailable_metrics_stay_null() {
        let event = super::AudioEvent::AecStats {
            stats: livecode_voice::aec::AecStats {
                at: 1.0,
                ..Default::default()
            },
        };
        let value = serde_json::to_value(event).unwrap();
        assert_eq!(value["type"], "audio.aecStats");
        assert_eq!(value["at"], 1.0);
        assert_eq!(value["delayMs"], serde_json::Value::Null);
        assert_eq!(value["divergentFilterFraction"], serde_json::Value::Null);
    }
}
