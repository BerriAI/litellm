//! Tencent TokenHub image generation (reference `litellm/llms/tencent/image_generation`, read
//! 2026-12-04): `POST {base}/wand/si-image/generation`, an OpenAI-shaped body for one image and an
//! answer whose usage is `tokenhub_usage.total_tokens`, billed as image output tokens. The vendor
//! returns one image per request, so `n` above 1 is refused; `background = auto` is the vendor's
//! default and is not sent. An edit sends the same body plus `images`, its uploaded images read
//! whole within the edit cap as `data:` URLs (reference `litellm/llms/tencent/image_edit`).

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, images};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::edit_wire::{data_url, edit_fields};
use crate::exchange::{malformed, refused};
use crate::services::{BufferedFile, ServiceImpl};
use crate::spec::SpecService;

const AUTO: &str = "auto";

pub(super) struct TencentImages;

#[derive(Deserialize)]
struct Wire {
    created: u64,
    data: Vec<Item>,
    tokenhub_usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct Item {
    url: Option<String>,
    b64_json: Option<String>,
    size: Option<String>,
    output_format: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    total_tokens: u64,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

impl ServiceImpl for TencentImages {
    fn service(&self) -> SpecService {
        SpecService::ImagesGenerate
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: images::GenerateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.n.is_some_and(|n| n != 1)
            || request.quality.is_some()
            || request.output_compression.is_some()
            || request.stream.is_some()
            || request.partial_images.is_some()
            || request.moderation.is_some()
            || request.style.is_some()
            || request.safety_identifier.is_some()
            || !request.extra.is_empty();
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(request.model)),
            ("prompt".to_owned(), Value::String(request.prompt)),
        ]);
        let optional = [
            ("size", request.size),
            ("response_format", request.response_format),
            ("output_format", request.output_format),
            ("user", request.user),
            ("background", request.background.filter(|b| b != AUTO)),
        ];
        for (name, value) in optional {
            if let Some(value) = value {
                wire.insert(name.to_owned(), Value::String(value));
            }
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let mut extra = Extra::new();
        if let Some(first) = wire.data.first() {
            if let Some(size) = &first.size {
                extra.insert("size".to_owned(), Value::String(size.clone()));
            }
            if let Some(format) = &first.output_format {
                extra.insert("output_format".to_owned(), Value::String(format.clone()));
            }
        }
        let usage = wire
            .tokenhub_usage
            .map(|usage| {
                serde_json::from_value::<images::Usage>(json!({
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": usage.total_tokens,
                    "total_tokens": usage.total_tokens,
                }))
                .map_err(|_| malformed())
            })
            .transpose()?;
        let canonical = images::Response {
            created: Some(wire.created),
            data: wire
                .data
                .into_iter()
                .map(|item| images::ImageData {
                    b64_json: item.b64_json,
                    url: item.url,
                    revised_prompt: None,
                    extra: Extra::new(),
                })
                .collect(),
            usage,
            extra,
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}

pub(super) struct TencentImageEdit;

impl ServiceImpl for TencentImageEdit {
    fn service(&self) -> SpecService {
        SpecService::ImagesEdit
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, _request: Value) -> Result<Value, UpstreamError> {
        Err(unsupported())
    }

    fn buffers_upload(&self) -> bool {
        true
    }

    /// The generation body plus `images`, the uploaded images as data URLs. Vendor fields the
    /// canonical edit does not name (the reference nests them) are refused.
    fn edit_request(
        &self,
        fields: Value,
        images: Vec<BufferedFile>,
    ) -> Result<Value, UpstreamError> {
        let request = edit_fields(fields)?;
        let unsupported_field = images.is_empty()
            || request.n.is_some_and(|n| n != 1)
            || request.quality.is_some()
            || request.output_compression.is_some()
            || request.input_fidelity.is_some()
            || request.stream.is_some()
            || request.partial_images.is_some()
            || request.safety_identifier.is_some()
            || !request.extra.is_empty();
        if unsupported_field {
            return Err(unsupported());
        }
        let urls = images
            .iter()
            .map(|image| data_url(image).map(Value::String))
            .collect::<Result<Vec<_>, _>>()?;
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(request.model)),
            ("prompt".to_owned(), Value::String(request.prompt)),
            ("images".to_owned(), Value::Array(urls)),
        ]);
        let optional = [
            ("size", request.size),
            ("response_format", request.response_format),
            ("output_format", request.output_format),
            ("user", request.user),
            ("background", request.background.filter(|b| b != AUTO)),
        ];
        for (name, value) in optional {
            if let Some(value) = value {
                wire.insert(name.to_owned(), Value::String(value));
            }
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        TencentImages.response(wire)
    }
}
