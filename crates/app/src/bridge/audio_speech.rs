//! Speech through a chat model with audio output (design §7.5.4): `POST /v1/audio/speech`
//! becomes a chat request for the text to say, and the audio the model answers with is billed as
//! the chat call's audio output tokens. Only this one bridge exists among the media families:
//! images, transcriptions, embeddings, rerank, OCR and video are served by deployments that speak
//! them natively and are never turned into another protocol.

use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_protocol::{audio, chat};
use serde_json::{Value, json};

use super::{BridgeError, LossyReport, Recorder, malformed};

/// What the chat model the request goes to offers.
#[derive(Debug, Clone, Copy)]
pub struct ChatCaps<'a> {
    /// The upstream model id of the chat deployment.
    pub target_model: &'a str,
    pub unsupported: UnsupportedPolicy,
    /// The model answers in audio.
    pub audio_output: bool,
}

/// The chat audio formats a speech format maps to, and whether the name changes on the way.
fn chat_format(format: Option<&str>) -> Option<(&'static str, bool)> {
    match format {
        None | Some("mp3") => Some(("mp3", false)),
        Some("wav") => Some(("wav", false)),
        Some("pcm") => Some(("pcm16", true)),
        Some(_) => None,
    }
}

pub fn request(
    src: &audio::SpeechRequest,
    caps: &ChatCaps<'_>,
) -> Result<(chat::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(caps.unsupported);
    if !caps.audio_output {
        return Err(BridgeError::Unsupported {
            field: "audio".to_owned(),
        });
    }
    rec.unknown("", &src.extra, &[])?;
    let Value::String(voice) = &src.voice else {
        return Err(BridgeError::Unsupported {
            field: "voice".to_owned(),
        });
    };
    rec.mapped("voice");
    let (format, renamed) =
        chat_format(src.response_format.as_deref()).ok_or_else(|| BridgeError::Unsupported {
            field: "response_format".to_owned(),
        })?;
    if renamed {
        rec.mapped("response_format");
    }
    rec.unsupported_if(src.speed.is_some(), "speed")?;
    rec.unsupported_if(src.stream_format.as_deref() == Some("sse"), "stream_format")?;
    rec.mapped("input");
    let instructions = src.instructions.as_ref().map(|text| {
        rec.mapped("instructions");
        json!({ "role": "system", "content": text })
    });
    let messages: Vec<Value> = instructions
        .into_iter()
        .chain(std::iter::once(
            json!({ "role": "user", "content": src.input }),
        ))
        .collect();
    let request = serde_json::from_value(json!({
        "model": caps.target_model,
        "messages": messages,
        "modalities": ["text", "audio"],
        "audio": { "voice": voice, "format": format },
    }))
    .map_err(|_| malformed("input"))?;
    Ok((request, rec.finish()))
}
