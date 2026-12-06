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

const MODELS: [&str; 2] = ["gen4_image", "gemini_2.5_flash"];
const SUBMIT: &str = "text_to_image";
const TASKS: &str = "tasks";
const DEFAULT_RATIO: &str = "1920:1080";
const RATIOS: [(&str, &str); 5] = [
    ("1024x1024", "1024:1024"),
    ("1792x1024", "1792:1024"),
    ("1024x1792", "1024:1792"),
    ("1920x1080", "1920:1080"),
    ("1080x1920", "1080:1920"),
];
const MAX_ID_LEN: usize = 128;

pub(super) struct RunwaymlImages;

#[derive(Deserialize)]
struct Submitted {
    id: String,
}

#[derive(Deserialize)]
struct Task {
    status: String,
    output: Option<Vec<Value>>,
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

fn forwarded(wire: &mut Map<String, Value>, extra: &Extra) -> Result<(), UpstreamError> {
    for (name, value) in extra {
        if name != "seed" || !(value.is_i64() || value.is_u64()) {
            return Err(unsupported());
        }
        wire.insert(name.clone(), value.clone());
    }
    Ok(())
}

fn image_url(item: &Value) -> Result<Value, UpstreamError> {
    let text = match item {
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
    Ok(json!({"url": text}))
}

impl ServiceImpl for RunwaymlImages {
    fn service(&self) -> SpecService {
        SpecService::ImagesGenerate
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &["seed"]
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
        let model = model_name(&request.model)?;
        let unsupported_field = request.stream == Some(true)
            || request.n.is_some_and(|n| n != 1)
            || request
                .response_format
                .as_deref()
                .is_some_and(|f| f != "url")
            || request
                .quality
                .as_deref()
                .is_some_and(|q| !matches!(q, "standard" | "auto"))
            || request.output_format.is_some()
            || request.output_compression.is_some()
            || request.partial_images.is_some()
            || request.moderation.is_some()
            || request.background.is_some()
            || request.style.is_some()
            || request.safety_identifier.is_some();
        if unsupported_field {
            return Err(unsupported());
        }
        let ratio = match request.size.as_deref() {
            None => DEFAULT_RATIO,
            Some(size) => RATIOS
                .iter()
                .find(|(openai, _)| *openai == size)
                .map(|(_, ratio)| *ratio)
                .ok_or_else(unsupported)?,
        };
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(model)),
            ("promptText".to_owned(), Value::String(request.prompt)),
            ("ratio".to_owned(), Value::String(ratio.to_owned())),
        ]);
        forwarded(&mut wire, &request.extra)?;
        Ok(Value::Object(wire))
    }

    fn response(&self, _wire: Bytes) -> Result<Bytes, UpstreamError> {
        Err(refused(UpstreamErrorClass::Server))
    }

    fn submit_path(&self, model: &str) -> Result<Vec<String>, UpstreamError> {
        model_name(model).map(|_| vec![SUBMIT.to_owned()])
    }

    fn polling_url(&self, submitted: Bytes) -> Result<PollTarget, UpstreamError> {
        let submitted: Submitted = serde_json::from_slice(&submitted).map_err(|_| malformed())?;
        let valid = !submitted.id.is_empty()
            && submitted.id.len() <= MAX_ID_LEN
            && submitted
                .id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if !valid {
            return Err(malformed());
        }
        Ok(PollTarget::Under(vec![TASKS.to_owned(), submitted.id]))
    }

    fn poll_result(&self, polled: Bytes) -> Result<PollStep, UpstreamError> {
        let task: Task = serde_json::from_slice(&polled).map_err(|_| malformed())?;
        match task.status.as_str() {
            "PENDING" | "RUNNING" | "THROTTLED" => Ok(PollStep::Running),
            "SUCCEEDED" => {
                let items = task
                    .output
                    .filter(|o| !o.is_empty())
                    .ok_or_else(malformed)?;
                let data = items.iter().map(image_url).collect::<Result<Vec<_>, _>>()?;
                serde_json::to_vec(&json!({"data": data}))
                    .map(|bytes| PollStep::Done(Bytes::from(bytes)))
                    .map_err(|_| malformed())
            }
            "FAILED" | "CANCELLED" => Err(sent_failure(UpstreamErrorClass::Server)),
            _ => Err(malformed()),
        }
    }
}
