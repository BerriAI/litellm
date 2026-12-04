//! DashScope video generation (reference `litellm/llms/dashscope/videos/transformation.py`, read
//! 2026-12-04). A task is created at `/api/v1/services/aigc/video-generation/video-synthesis` with
//! the `X-DashScope-Async: enable` header and polled at `/api/v1/tasks/{task_id}`, both on the
//! root of the deployment's host, not below the compatible-mode base. The task status literal is
//! the job status, the spec's `status_map` ends the job. Only a finished task carries the billed
//! seconds (`usage.duration`), its size and its clip URL.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, Nullable, video};
use serde::Deserialize;
use serde_json::{Map, Number, Value, json};
use url::Url;

use super::video_wire::{digits, encode, safe_code, size_of, unsupported, whole_seconds};
use crate::exchange::{malformed, sent_failure};
use crate::services::{JobLocation, RawBody, ServiceImpl};
use crate::spec::SpecService;

const SUBMIT_PATH: &str = "/api/v1/services/aigc/video-generation/video-synthesis";
const TASKS_PATH: [&str; 3] = ["api", "v1", "tasks"];
const ASYNC_HEADER: &str = "x-dashscope-async";
const JSON: &str = "application/json";
const NOT_FOUND: u16 = 404;
const UNKNOWN: &str = "UNKNOWN";
const SUCCEEDED: &str = "SUCCEEDED";
const ENDED_WITHOUT_CLIP: [&str; 2] = ["FAILED", "CANCELED"];
const RUNNING: [&str; 3] = ["PENDING", "RUNNING", "SUSPENDED"];
const RATIOS: [(u32, u32); 5] = [(16, 9), (9, 16), (1, 1), (4, 3), (3, 4)];
const TIERS: [(u32, &str); 2] = [(600, "480P"), (900, "720P")];
const TOP_TIER: &str = "1080P";

pub(super) struct DashscopeVideo;

#[derive(Deserialize)]
struct Wire {
    output: Option<Output>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Output {
    task_id: String,
    task_status: String,
    video_url: Option<String>,
    code: Option<String>,
}

#[derive(Deserialize)]
struct Usage {
    duration: Option<Number>,
    #[serde(rename = "SR")]
    sr: Option<u64>,
    ratio: Option<String>,
}

/// The ratio of a `WIDTHxHEIGHT` size is the supported one nearest in log distance; the
/// resolution tier is the one the shortest side falls in (the vendor prices by tier, an unmapped
/// size would bill at the top tier).
fn size_fields(size: &str) -> Result<(String, &'static str), UpstreamError> {
    let (width, height) = size.split_once('x').ok_or_else(unsupported)?;
    let (width, height) = digits(width)
        .zip(digits(height))
        .filter(|(width, height)| *width > 0 && *height > 0)
        .ok_or_else(unsupported)?;
    let distance = |(ratio_width, ratio_height): &(u32, u32)| {
        ((f64::from(width) * f64::from(*ratio_height))
            / (f64::from(height) * f64::from(*ratio_width)))
        .ln()
        .abs()
    };
    let (ratio_width, ratio_height) = RATIOS
        .iter()
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .ok_or_else(unsupported)?;
    let shortest = width.min(height);
    let tier = TIERS
        .iter()
        .find(|(threshold, _)| shortest < *threshold)
        .map_or(TOP_TIER, |(_, label)| label);
    Ok((format!("{ratio_width}:{ratio_height}"), tier))
}

impl ServiceImpl for DashscopeVideo {
    fn service(&self) -> SpecService {
        SpecService::VideoCreate
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: video::CreateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        if !request.extra.is_empty() {
            return Err(unsupported());
        }
        let model = request.model.ok_or_else(unsupported)?;
        let input = Map::from_iter([("prompt".to_owned(), Value::String(request.prompt))]);
        let mut parameters = Map::new();
        if let Some(seconds) = request.seconds.as_deref() {
            parameters.insert("duration".to_owned(), json!(whole_seconds(seconds)?));
        }
        if let Some(size) = request.size.as_deref() {
            let (ratio, resolution) = size_fields(size)?;
            parameters.insert("ratio".to_owned(), Value::String(ratio));
            parameters.insert(
                "resolution".to_owned(),
                Value::String(resolution.to_owned()),
            );
        }
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(model)),
            ("input".to_owned(), Value::Object(input)),
        ]);
        if !parameters.is_empty() {
            wire.insert("parameters".to_owned(), Value::Object(parameters));
        }
        Ok(Value::Object(wire))
    }

    fn raw_request(&self, request: &Value) -> Result<Option<RawBody>, UpstreamError> {
        let body = serde_json::to_vec(&self.request(request.clone())?).map_err(|_| malformed())?;
        Ok(Some(RawBody {
            content_type: JSON,
            body: Bytes::from(body),
            headers: vec![(ASYNC_HEADER, "enable".to_owned())],
        }))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        self.job_response(None, wire)
    }

    fn job_response(&self, _job: Option<&str>, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let Some(output) = wire.output else {
            return Err(sent_failure(UpstreamErrorClass::BadRequest));
        };
        let status = output.task_status;
        if status == UNKNOWN {
            return Err(UpstreamError {
                status: Some(NOT_FOUND),
                ..sent_failure(UpstreamErrorClass::NotFound)
            });
        }
        let known = status == SUCCEEDED
            || RUNNING.contains(&status.as_str())
            || ENDED_WITHOUT_CLIP.contains(&status.as_str());
        if !known || output.task_id.is_empty() {
            return Err(malformed());
        }
        let mut extra = Extra::new();
        let mut seconds = None;
        let mut size = None;
        if status == SUCCEEDED {
            if let Some(url) = output
                .video_url
                .filter(|url| Url::parse(url).is_ok_and(|parsed| parsed.scheme() == "https"))
            {
                extra.insert("video_url".to_owned(), Value::String(url));
            }
            seconds = wire
                .usage
                .as_ref()
                .and_then(|usage| usage.duration.as_ref())
                .map(Number::to_string);
            size = wire
                .usage
                .as_ref()
                .and_then(|usage| size_of(usage.sr?, usage.ratio.as_deref()?));
            if seconds.is_none() {
                return Err(malformed());
            }
        } else if ENDED_WITHOUT_CLIP.contains(&status.as_str())
            && let Some(code) = output.code.filter(|code| safe_code(code))
        {
            extra.insert("error".to_owned(), json!({"code": code}));
        }
        let canonical = video::Video {
            id: output.task_id,
            status,
            object: Some("video".to_owned()),
            model: None,
            size,
            seconds,
            progress: None,
            completed_at: Nullable::Absent,
            extra,
        };
        encode(&canonical)
    }

    fn absolute_path(&self, _base_path: &str, _model: &str) -> Option<String> {
        Some(SUBMIT_PATH.to_owned())
    }

    fn job_location(&self, job: &str) -> Option<JobLocation> {
        Some(JobLocation {
            segments: TASKS_PATH
                .iter()
                .map(|segment| (*segment).to_owned())
                .chain([job.to_owned()])
                .collect(),
            query: Vec::new(),
        })
    }
}
