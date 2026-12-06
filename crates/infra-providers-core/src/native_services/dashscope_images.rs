//! DashScope image generation (reference `litellm/llms/dashscope/image_generation`, read
//! 2026-12-04): `POST {host}/api/v1/services/aigc/multimodal-generation/generation`, on the root of
//! the deployment's host, with the prompt as one user message and `size` written `WIDTH*HEIGHT`.
//! The images are the `image` URLs of `output.choices[].message.content[]` and are handed to the
//! client as URLs, the gateway fetches none of them. A body that names an error `code` and no
//! `output` is the vendor's refusal. An edit sends its uploaded images, read whole within the
//! edit cap, as `data:` URLs in the same endpoint's user message (reference
//! `litellm/llms/dashscope/image_edit`).

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, images};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::edit_wire::{carries_unsupported, data_url, edit_fields, flag, whole};
use super::video_wire::digits;
use crate::exchange::{malformed, refused, sent_failure};
use crate::services::{BufferedFile, ServiceImpl};
use crate::spec::SpecService;

const GENERATION_PATH: &str = "/api/v1/services/aigc/multimodal-generation/generation";

pub(super) struct DashscopeImages;

#[derive(Deserialize)]
struct Wire {
    output: Option<Output>,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct Output {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct Message {
    content: Vec<Part>,
}

#[derive(Deserialize)]
struct Part {
    image: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    output_width: Option<u32>,
    output_height: Option<u32>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// `WIDTHxHEIGHT` as the vendor writes it, `WIDTH*HEIGHT`.
fn star_size(size: &str) -> Result<String, UpstreamError> {
    let (width, height) = size.split_once('x').ok_or_else(unsupported)?;
    digits(width)
        .zip(digits(height))
        .filter(|(width, height)| *width > 0 && *height > 0)
        .map(|(width, height)| format!("{width}*{height}"))
        .ok_or_else(unsupported)
}

impl ServiceImpl for DashscopeImages {
    fn service(&self) -> SpecService {
        SpecService::ImagesGenerate
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: images::GenerateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.quality.is_some()
            || request.response_format.is_some()
            || request.output_format.is_some()
            || request.output_compression.is_some()
            || request.stream.is_some()
            || request.partial_images.is_some()
            || request.moderation.is_some()
            || request.background.is_some()
            || request.style.is_some()
            || request.user.is_some()
            || request.safety_identifier.is_some()
            || !request.extra.is_empty();
        if unsupported_field {
            return Err(unsupported());
        }
        let mut parameters = Map::new();
        if let Some(size) = request.size.as_deref() {
            parameters.insert("size".to_owned(), Value::String(star_size(size)?));
        }
        if let Some(n) = request.n {
            parameters.insert("n".to_owned(), json!(n));
        }
        Ok(json!({
            "model": request.model,
            "input": {"messages": [{"role": "user", "content": [{"text": request.prompt}]}]},
            "parameters": parameters,
        }))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let Some(output) = wire.output else {
            return Err(sent_failure(UpstreamErrorClass::BadRequest));
        };
        let data: Vec<images::ImageData> = output
            .choices
            .into_iter()
            .flat_map(|choice| choice.message.content)
            .filter_map(|part| part.image.filter(|url| !url.is_empty()))
            .map(|url| images::ImageData {
                b64_json: None,
                url: Some(url),
                revised_prompt: None,
                extra: Extra::new(),
            })
            .collect();
        if data.is_empty() {
            return Err(malformed());
        }
        let mut extra = Extra::new();
        if let Some((width, height)) = wire
            .usage
            .and_then(|usage| usage.output_width.zip(usage.output_height))
        {
            extra.insert("size".to_owned(), json!(format!("{width}x{height}")));
        }
        let canonical = images::Response {
            created: None,
            data,
            usage: None,
            extra,
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn absolute_path(&self, _base_path: &str, _model: &str) -> Option<String> {
        Some(GENERATION_PATH.to_owned())
    }
}

const MAX_INPUT_IMAGES: usize = 3;

pub(super) struct DashscopeImageEdit;

/// The `parameters` of an edit that are not `size` or `n`: the vendor's own, as the reference
/// lists them. A value of the wrong kind, or any other name, is refused.
fn edit_parameter(name: &str, value: &Value) -> Result<Value, UpstreamError> {
    match name {
        "negative_prompt" => value.as_str().map(|text| json!(text)),
        "prompt_extend" | "watermark" => flag(value).map(|flag| json!(flag)),
        "seed" => whole(value).map(|seed| json!(seed)),
        _ => None,
    }
    .ok_or_else(unsupported)
}

impl ServiceImpl for DashscopeImageEdit {
    fn service(&self) -> SpecService {
        SpecService::ImagesEdit
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &["negative_prompt", "prompt_extend", "watermark", "seed"]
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

    /// The images as data URLs, at most three, then the prompt, in one user message.
    fn edit_request(
        &self,
        fields: Value,
        images: Vec<BufferedFile>,
    ) -> Result<Value, UpstreamError> {
        let request = edit_fields(fields)?;
        if images.is_empty() || images.len() > MAX_INPUT_IMAGES || carries_unsupported(&request) {
            return Err(unsupported());
        }
        let mut parameters = Map::new();
        if let Some(size) = request.size.as_deref() {
            parameters.insert("size".to_owned(), Value::String(star_size(size)?));
        }
        if let Some(n) = request.n {
            parameters.insert("n".to_owned(), json!(n));
        }
        for (name, value) in &request.extra {
            parameters.insert(name.clone(), edit_parameter(name, value)?);
        }
        let mut content = images
            .iter()
            .map(|image| data_url(image).map(|url| json!({"image": url})))
            .collect::<Result<Vec<_>, _>>()?;
        content.push(json!({"text": request.prompt}));
        Ok(json!({
            "model": request.model,
            "input": {"messages": [{"role": "user", "content": content}]},
            "parameters": parameters,
        }))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        DashscopeImages.response(wire)
    }

    fn absolute_path(&self, base_path: &str, model: &str) -> Option<String> {
        DashscopeImages.absolute_path(base_path, model)
    }
}
