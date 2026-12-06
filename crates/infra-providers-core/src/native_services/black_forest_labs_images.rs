use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, images};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::exchange::{malformed, refused, sent_failure};
use crate::services::{PollStep, PollTarget, ServiceImpl};
use crate::spec::SpecService;

const MODELS: [&str; 6] = [
    "flux-pro-1.1",
    "flux-pro-1.1-ultra",
    "flux-dev",
    "flux-pro",
    "flux-kontext-pro",
    "flux-kontext-max",
];
const ULTRA: &str = "ultra";
const MAX_IMAGES: u32 = 4;
const DEFAULT_FORMAT: &str = "png";
const MODERATED: [&str; 2] = ["Content Moderated", "Request Moderated"];
const FAILED: [&str; 3] = ["Error", "Failed", "Task not found"];

pub(super) struct BlackForestLabsImages;

#[derive(Deserialize)]
struct Submitted {
    polling_url: Option<String>,
    errors: Option<Value>,
}

#[derive(Deserialize)]
struct Polled {
    status: String,
    result: Option<Value>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn model_name(model: &str) -> Result<String, UpstreamError> {
    let lower = model.to_ascii_lowercase();
    MODELS
        .contains(&lower.as_str())
        .then_some(lower)
        .ok_or_else(unsupported)
}

fn dimensions(size: &str) -> Result<(u32, u32), UpstreamError> {
    let (width, height) = size.split_once('x').ok_or_else(unsupported)?;
    let width = width.parse::<u32>().map_err(|_| unsupported())?;
    let height = height.parse::<u32>().map_err(|_| unsupported())?;
    if width == 0 || height == 0 {
        return Err(unsupported());
    }
    Ok((width, height))
}

fn forwarded(wire: &mut Map<String, Value>, extra: &Extra) -> Result<(), UpstreamError> {
    for (name, value) in extra {
        let typed = match name.as_str() {
            "seed" | "safety_tolerance" => value.is_i64() || value.is_u64(),
            "prompt_upsampling" | "raw" => value.is_boolean(),
            "aspect_ratio" => value.is_string(),
            _ => false,
        };
        if !typed {
            return Err(unsupported());
        }
        wire.insert(name.clone(), value.clone());
    }
    Ok(())
}

fn sample_url(url: &Value) -> Result<String, UpstreamError> {
    let text = match url {
        Value::String(text) => text,
        Value::Object(fields) => match fields.get("url") {
            Some(Value::String(text)) => text,
            _ => return Err(malformed()),
        },
        _ => return Err(malformed()),
    };
    let parsed = Url::parse(text).map_err(|_| malformed())?;
    if parsed.scheme() != "https" {
        return Err(malformed());
    }
    Ok(text.clone())
}

fn images_of(result: Option<Value>) -> Result<Vec<String>, UpstreamError> {
    match result {
        Some(Value::Object(fields)) => match fields.get("sample") {
            Some(sample) => Ok(vec![sample_url(sample)?]),
            None => Err(malformed()),
        },
        Some(Value::Array(items)) if !items.is_empty() => {
            items.iter().map(sample_url).collect::<Result<_, _>>()
        }
        _ => Err(malformed()),
    }
}

impl ServiceImpl for BlackForestLabsImages {
    fn service(&self) -> SpecService {
        SpecService::ImagesGenerate
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &[
            "seed",
            "safety_tolerance",
            "prompt_upsampling",
            "raw",
            "aspect_ratio",
        ]
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn polls(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: images::GenerateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let ultra = model_name(&request.model)?.contains(ULTRA);
        let unsupported_field = request.stream == Some(true)
            || request
                .response_format
                .as_deref()
                .is_some_and(|f| f != "url")
            || request.output_compression.is_some()
            || request.partial_images.is_some()
            || request.moderation.is_some()
            || request.background.is_some()
            || request.style.is_some()
            || request.safety_identifier.is_some();
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([
            ("prompt".to_owned(), Value::String(request.prompt)),
            (
                "output_format".to_owned(),
                Value::String(
                    request
                        .output_format
                        .unwrap_or_else(|| DEFAULT_FORMAT.to_owned()),
                ),
            ),
        ]);
        if let Some(size) = request.size.as_deref() {
            let (width, height) = dimensions(size)?;
            wire.insert("width".to_owned(), json!(width));
            wire.insert("height".to_owned(), json!(height));
        }
        match request.n.unwrap_or(1) {
            1 => {}
            n @ 2..=MAX_IMAGES if ultra => {
                wire.insert("num_images".to_owned(), json!(n));
            }
            _ => return Err(unsupported()),
        }
        match request.quality.as_deref() {
            None | Some("standard" | "auto") => {}
            Some("hd") if ultra => {
                wire.insert("raw".to_owned(), Value::Bool(true));
            }
            Some(_) => return Err(unsupported()),
        }
        forwarded(&mut wire, &request.extra)?;
        Ok(Value::Object(wire))
    }

    fn response(&self, _wire: Bytes) -> Result<Bytes, UpstreamError> {
        Err(refused(UpstreamErrorClass::Server))
    }

    fn submit_path(&self, model: &str) -> Result<Vec<String>, UpstreamError> {
        model_name(model).map(|name| vec![name])
    }

    fn polling_url(&self, submitted: Bytes) -> Result<PollTarget, UpstreamError> {
        let submitted: Submitted = serde_json::from_slice(&submitted).map_err(|_| malformed())?;
        if submitted.errors.is_some() {
            return Err(sent_failure(UpstreamErrorClass::BadRequest));
        }
        submitted
            .polling_url
            .map(PollTarget::Url)
            .ok_or_else(malformed)
    }

    fn poll_result(&self, polled: Bytes) -> Result<PollStep, UpstreamError> {
        let polled: Polled = serde_json::from_slice(&polled).map_err(|_| malformed())?;
        match polled.status.as_str() {
            "Pending" => Ok(PollStep::Running),
            "Ready" => {
                let data: Vec<Value> = images_of(polled.result)?
                    .into_iter()
                    .map(|url| json!({"url": url}))
                    .collect();
                serde_json::to_vec(&json!({"data": data}))
                    .map(|bytes| PollStep::Done(Bytes::from(bytes)))
                    .map_err(|_| malformed())
            }
            status if MODERATED.contains(&status) => {
                Err(sent_failure(UpstreamErrorClass::ContentPolicy))
            }
            status if FAILED.contains(&status) => Err(sent_failure(UpstreamErrorClass::Server)),
            _ => Err(malformed()),
        }
    }
}
