use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, video};
use serde::Deserialize;
use serde_json::{Map, Number, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const PENDING: &str = "pending";
const FAILED: &str = "failed";
const MIN_SECONDS: u64 = 1;
const MAX_SECONDS: u64 = 15;
const RESOLUTIONS: [u32; 3] = [480, 720, 1080];
const ERROR_CODES: [&str; 5] = [
    "invalid_argument",
    "permission_denied",
    "failed_precondition",
    "service_unavailable",
    "internal_error",
];

pub(super) struct XaiVideo;

#[derive(Deserialize)]
struct Wire {
    request_id: Option<String>,
    status: Option<String>,
    model: Option<String>,
    video: Option<Clip>,
    error: Option<WireError>,
}

#[derive(Deserialize)]
struct Clip {
    url: Option<String>,
    duration: Option<Number>,
    respect_moderation: Option<bool>,
}

#[derive(Deserialize)]
struct WireError {
    code: Option<String>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn duration(seconds: &str) -> Result<u64, UpstreamError> {
    seconds
        .parse::<u64>()
        .ok()
        .filter(|seconds| (MIN_SECONDS..=MAX_SECONDS).contains(seconds))
        .ok_or_else(unsupported)
}

fn resolution(size: &str) -> Result<String, UpstreamError> {
    let (width, height) = size.split_once('x').ok_or_else(unsupported)?;
    let side = width
        .parse::<u32>()
        .ok()
        .zip(height.parse::<u32>().ok())
        .map(|(width, height)| width.min(height))
        .filter(|side| RESOLUTIONS.contains(side))
        .ok_or_else(unsupported)?;
    Ok(format!("{side}p"))
}

impl ServiceImpl for XaiVideo {
    fn service(&self) -> SpecService {
        SpecService::VideoCreate
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: video::CreateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        if !request.extra.is_empty() {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([("prompt".to_owned(), Value::String(request.prompt))]);
        if let Some(model) = request.model {
            wire.insert("model".to_owned(), Value::String(model));
        }
        if let Some(seconds) = request.seconds {
            wire.insert("duration".to_owned(), json!(duration(&seconds)?));
        }
        if let Some(size) = request.size {
            wire.insert("resolution".to_owned(), Value::String(resolution(&size)?));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        self.job_response(None, wire)
    }

    fn job_response(&self, job: Option<&str>, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let id = wire
            .request_id
            .or_else(|| job.map(str::to_owned))
            .ok_or_else(malformed)?;
        let status = wire.status.unwrap_or_else(|| PENDING.to_owned());
        let clip = wire.video;
        let mut extra = Extra::new();
        if let Some(url) = clip.as_ref().and_then(|clip| clip.url.clone()) {
            extra.insert("video_url".to_owned(), Value::String(url));
        }
        if let Some(allowed) = clip.as_ref().and_then(|clip| clip.respect_moderation) {
            extra.insert("respect_moderation".to_owned(), Value::Bool(allowed));
        }
        if status == FAILED {
            let code = wire
                .error
                .and_then(|error| error.code)
                .filter(|code| ERROR_CODES.contains(&code.as_str()));
            if let Some(code) = code {
                extra.insert("error".to_owned(), json!({"code": code}));
            }
        }
        let canonical = video::Video {
            id,
            status,
            object: Some("video".to_owned()),
            model: wire.model,
            size: None,
            seconds: clip
                .and_then(|clip| clip.duration)
                .map(|seconds| seconds.to_string()),
            progress: None,
            completed_at: litellm_protocol::Nullable::Absent,
            extra,
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn submit_segments(&self) -> &'static [&'static str] {
        &["generations"]
    }
}
