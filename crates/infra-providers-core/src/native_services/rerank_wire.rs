//! The parts of a rerank wire that Fireworks, DeepInfra, Hugging Face and NVIDIA NIM read the same
//! way.

use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use serde_json::Value;

use crate::exchange::refused;

pub(super) fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// The text of a document that is a string or a `{text}` object; any other shape is refused.
pub(super) fn text_of(document: &Value) -> Result<Value, UpstreamError> {
    match document {
        Value::String(_) => Ok(document.clone()),
        Value::Object(fields) if fields.len() == 1 => match fields.get("text") {
            Some(text @ Value::String(_)) => Ok(text.clone()),
            _ => Err(unsupported()),
        },
        _ => Err(unsupported()),
    }
}

/// A model path of plain `owner/name` segments: letters, digits, `-`, `_` and `.`, none of them
/// `.` or `..`.
pub(super) fn is_model_path(model: &str) -> bool {
    model.split('/').all(|segment| {
        !matches!(segment, "" | "." | "..")
            && segment
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    })
}
