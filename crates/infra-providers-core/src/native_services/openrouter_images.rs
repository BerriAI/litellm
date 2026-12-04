//! OpenRouter image generation (reference `litellm/llms/openrouter/image_generation`, read
//! 2026-12-04): the image model is called as a chat completion whose answer carries the images in
//! `choices[].message.images[].image_url.url`, a `data:` URL for inline bytes. `size` becomes
//! `image_config.aspect_ratio` and `quality` `image_config.image_size` by the reference's tables
//! (an unknown size is `1:1`, an unknown quality sends no `image_size`). The usage is the text
//! prompt tokens in and the image tokens out, the vendor's own `cost` quote is never read. An edit
//! is the same chat call with the uploaded images, read whole within the edit cap, as `image_url`
//! data URLs (reference `litellm/llms/openrouter/image_edit`).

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

const DEFAULT_ASPECT_RATIO: &str = "1:1";
const ASPECT_RATIOS: [(&str, &str); 8] = [
    ("256x256", "1:1"),
    ("512x512", "1:1"),
    ("1024x1024", "1:1"),
    ("1536x1024", "3:2"),
    ("1792x1024", "16:9"),
    ("1024x1536", "2:3"),
    ("1024x1792", "9:16"),
    ("auto", "1:1"),
];
const IMAGE_SIZES: [(&str, &str); 6] = [
    ("low", "1K"),
    ("standard", "1K"),
    ("medium", "2K"),
    ("high", "4K"),
    ("hd", "4K"),
    ("auto", "1K"),
];
const DATA_URL: &str = "data:";

pub(super) struct OpenrouterImages;

#[derive(Deserialize)]
struct Wire {
    choices: Vec<Choice>,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct Message {
    images: Option<Vec<WireImage>>,
}

#[derive(Deserialize)]
struct WireImage {
    image_url: ImageUrl,
}

#[derive(Deserialize)]
struct ImageUrl {
    url: String,
}

#[derive(Deserialize)]
struct WireUsage {
    prompt_tokens: Option<u64>,
    total_tokens: Option<u64>,
    completion_tokens_details: Option<CompletionDetails>,
}

#[derive(Deserialize)]
struct CompletionDetails {
    image_tokens: Option<u64>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn lookup(table: &[(&str, &'static str)], key: &str) -> Option<&'static str> {
    table
        .iter()
        .find(|(name, _)| *name == key)
        .map(|(_, value)| *value)
}

/// The image of a URL the vendor returns: a `data:` URL carries its base64 after the comma.
fn image_data(url: String) -> images::ImageData {
    let inline = url
        .strip_prefix(DATA_URL)
        .and_then(|rest| rest.split_once(','))
        .map(|(_, payload)| payload.to_owned());
    match inline {
        Some(b64_json) => images::ImageData {
            b64_json: Some(b64_json),
            url: None,
            revised_prompt: None,
            extra: Extra::new(),
        },
        None => images::ImageData {
            b64_json: None,
            url: Some(url),
            revised_prompt: None,
            extra: Extra::new(),
        },
    }
}

impl ServiceImpl for OpenrouterImages {
    fn service(&self) -> SpecService {
        SpecService::ImagesGenerate
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: images::GenerateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.response_format.is_some()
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
        let mut config = Map::new();
        if let Some(size) = &request.size {
            let ratio = lookup(&ASPECT_RATIOS, size).unwrap_or(DEFAULT_ASPECT_RATIO);
            config.insert("aspect_ratio".to_owned(), json!(ratio));
        }
        if let Some(image_size) = request
            .quality
            .as_deref()
            .and_then(|quality| lookup(&IMAGE_SIZES, quality))
        {
            config.insert("image_size".to_owned(), json!(image_size));
        }
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(request.model)),
            (
                "messages".to_owned(),
                json!([{"role": "user", "content": request.prompt}]),
            ),
        ]);
        if !config.is_empty() {
            wire.insert("image_config".to_owned(), Value::Object(config));
        }
        if let Some(n) = request.n {
            wire.insert("n".to_owned(), json!(n));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let data: Vec<images::ImageData> = wire
            .choices
            .into_iter()
            .flat_map(|choice| choice.message.images.unwrap_or_default())
            .map(|image| image.image_url.url)
            .filter(|url| !url.is_empty())
            .map(image_data)
            .collect();
        if data.is_empty() {
            return Err(malformed());
        }
        // Image tokens are what the vendor bills the image at; an answer that names none is
        // billed per image from the catalog, not at the text tokens alone.
        let usage = wire
            .usage
            .and_then(|usage| {
                let image_tokens = usage
                    .completion_tokens_details
                    .and_then(|details| details.image_tokens)
                    .filter(|tokens| *tokens > 0)?;
                let prompt = usage.prompt_tokens.unwrap_or(0);
                Some(serde_json::from_value::<images::Usage>(json!({
                    "input_tokens": prompt,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": prompt},
                    "output_tokens": image_tokens,
                    "total_tokens": usage.total_tokens.unwrap_or(0),
                })))
            })
            .transpose()
            .map_err(|_| malformed())?;
        let canonical = images::Response {
            created: None,
            data,
            usage,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}

pub(super) struct OpenrouterImageEdit;

impl ServiceImpl for OpenrouterImageEdit {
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

    /// The chat call of the reference: the uploaded images as `image_url` data URLs, then the
    /// prompt, with `modalities` asking for an image back. `size` and `quality` map as for a
    /// generation; the reference supports no other field.
    fn edit_request(
        &self,
        fields: Value,
        images: Vec<BufferedFile>,
    ) -> Result<Value, UpstreamError> {
        let request = edit_fields(fields)?;
        let unsupported_field = images.is_empty()
            || request.response_format.is_some()
            || request.output_format.is_some()
            || request.output_compression.is_some()
            || request.background.is_some()
            || request.input_fidelity.is_some()
            || request.stream.is_some()
            || request.partial_images.is_some()
            || request.user.is_some()
            || request.safety_identifier.is_some()
            || !request.extra.is_empty();
        if unsupported_field {
            return Err(unsupported());
        }
        let mut content = images
            .iter()
            .map(|image| {
                data_url(image).map(|url| json!({"type": "image_url", "image_url": {"url": url}}))
            })
            .collect::<Result<Vec<_>, _>>()?;
        content.push(json!({"type": "text", "text": request.prompt}));
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(request.model)),
            (
                "messages".to_owned(),
                json!([{"role": "user", "content": content}]),
            ),
            ("modalities".to_owned(), json!(["image", "text"])),
        ]);
        let mut config = Map::new();
        if let Some(size) = &request.size {
            let ratio = lookup(&ASPECT_RATIOS, size).unwrap_or(DEFAULT_ASPECT_RATIO);
            config.insert("aspect_ratio".to_owned(), json!(ratio));
        }
        if let Some(image_size) = request
            .quality
            .as_deref()
            .and_then(|quality| lookup(&IMAGE_SIZES, quality))
        {
            config.insert("image_size".to_owned(), json!(image_size));
        }
        if !config.is_empty() {
            wire.insert("image_config".to_owned(), Value::Object(config));
        }
        if let Some(n) = request.n {
            wire.insert("n".to_owned(), json!(n));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        OpenrouterImages.response(wire)
    }
}
