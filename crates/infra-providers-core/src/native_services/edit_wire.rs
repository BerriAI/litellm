//! The parts of an image edit that vendors taking the images inside a JSON body read the same way
//! (reference `litellm/llms/{dashscope,tencent,openrouter}/image_edit`, read 2026-12-04): the
//! uploaded images become `data:` URLs and the fields are read into the canonical edit request.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::images;
use serde_json::Value;

use super::video_wire::unsupported;
use crate::services::BufferedFile;

const PNG: &[u8] = &[0x89, b'P', b'N', b'G'];
const JPEG: &[u8] = &[0xFF, 0xD8, 0xFF];
const GIF: &[u8] = b"GIF8";
const RIFF: &[u8] = b"RIFF";
const WEBP: &[u8] = b"WEBP";
const IMAGE_PREFIX: &str = "image/";

/// The canonical edit request of the fields.
pub(super) fn edit_fields(fields: Value) -> Result<images::EditRequest, UpstreamError> {
    serde_json::from_value(fields).map_err(|_| unsupported())
}

/// Whether the edit names a field none of these vendors carry.
pub(super) fn carries_unsupported(request: &images::EditRequest) -> bool {
    request.quality.is_some()
        || request.response_format.is_some()
        || request.output_format.is_some()
        || request.output_compression.is_some()
        || request.background.is_some()
        || request.input_fidelity.is_some()
        || request.stream.is_some()
        || request.partial_images.is_some()
        || request.user.is_some()
        || request.safety_identifier.is_some()
}

/// The media type the bytes say they are, else the one the part declared when it is an image.
fn media_type(image: &BufferedFile) -> Option<String> {
    let bytes = image.bytes.as_ref();
    let sniffed = if bytes.starts_with(PNG) {
        Some("image/png")
    } else if bytes.starts_with(JPEG) {
        Some("image/jpeg")
    } else if bytes.starts_with(GIF) {
        Some("image/gif")
    } else if bytes.starts_with(RIFF) && bytes.get(8..12) == Some(WEBP) {
        Some("image/webp")
    } else {
        None
    };
    sniffed.map(str::to_owned).or_else(|| {
        image
            .content_type
            .as_deref()
            .filter(|declared| declared.starts_with(IMAGE_PREFIX))
            .map(str::to_owned)
    })
}

/// `data:<media type>;base64,<bytes>`; an image whose type is neither readable from its bytes nor
/// declared as an image is refused.
pub(super) fn data_url(image: &BufferedFile) -> Result<String, UpstreamError> {
    let media_type = media_type(image).ok_or_else(unsupported)?;
    Ok(format!(
        "data:{media_type};base64,{}",
        STANDARD.encode(&image.bytes)
    ))
}

/// A boolean form value: a JSON boolean or the text `true` or `false`.
pub(super) fn flag(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(flag) => Some(*flag),
        Value::String(text) => match text.as_str() {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// A whole form number: a JSON number or its digits as text.
pub(super) fn whole(value: &Value) -> Option<u64> {
    match value {
        Value::Number(number) => number.as_u64(),
        Value::String(text) => text
            .bytes()
            .all(|byte| byte.is_ascii_digit())
            .then(|| text.parse().ok())
            .flatten(),
        _ => None,
    }
}
