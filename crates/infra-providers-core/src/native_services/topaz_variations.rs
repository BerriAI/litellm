use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use jiff::Timestamp;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::images;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_SIDE: u64 = 32_768;
const MAX_SIDE_DIGITS: usize = 5;
const OUTPUT_FORMATS: [&str; 3] = ["jpeg", "jpg", "png"];
const OUTPUT_FORMAT: &str = "output_format";
const IMAGE_MAGIC: [&[u8]; 2] = [b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"];

pub(super) struct TopazVariations;

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn side(text: &str) -> Option<String> {
    let plain = !text.is_empty()
        && text.len() <= MAX_SIDE_DIGITS
        && text.bytes().all(|byte| byte.is_ascii_digit());
    let value: u64 = text.parse().ok().filter(|_| plain)?;
    (1..=MAX_SIDE).contains(&value).then(|| value.to_string())
}

fn dimensions(size: &str) -> Result<(String, String), UpstreamError> {
    let (width, height) = size.split_once('x').ok_or_else(unsupported)?;
    match (side(width), side(height)) {
        (Some(width), Some(height)) => Ok((width, height)),
        _ => Err(unsupported()),
    }
}

fn output_format(request: &images::VariationRequest) -> Result<Option<&str>, UpstreamError> {
    let mut extra = request.extra.iter();
    let Some((name, value)) = extra.next() else {
        return Ok(None);
    };
    let format = value
        .as_str()
        .filter(|format| name.as_str() == OUTPUT_FORMAT && OUTPUT_FORMATS.contains(format));
    match (format, extra.next()) {
        (Some(format), None) => Ok(Some(format)),
        _ => Err(unsupported()),
    }
}

impl ServiceImpl for TopazVariations {
    fn service(&self) -> SpecService {
        SpecService::ImagesVariation
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &[OUTPUT_FORMAT]
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn binary_answer(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        Ok(request)
    }

    fn form_fields(&self, fields: Value) -> Result<Value, UpstreamError> {
        let request: images::VariationRequest =
            serde_json::from_value(fields).map_err(|_| unsupported())?;
        let refused_field = request.n.is_some_and(|n| n != 1)
            || request
                .response_format
                .as_deref()
                .is_some_and(|format| format != "b64_json");
        if refused_field {
            return Err(unsupported());
        }
        let format = output_format(&request)?;
        let mut wire = Map::new();
        if let Some(size) = request.size.as_deref() {
            let (width, height) = dimensions(size)?;
            wire.insert("output_width".to_owned(), Value::String(width));
            wire.insert("output_height".to_owned(), Value::String(height));
        }
        if let Some(format) = format {
            wire.insert(OUTPUT_FORMAT.to_owned(), Value::String(format.to_owned()));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let is_image = IMAGE_MAGIC.iter().any(|magic| wire.starts_with(magic));
        if !is_image || wire.len() > MAX_IMAGE_BYTES {
            return Err(malformed());
        }
        let body = json!({
            "created": Timestamp::now().as_second(),
            "data": [{"b64_json": STANDARD.encode(&wire)}],
        });
        serde_json::to_vec(&body)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
