//! MiniMax video generation (reference `litellm/llms/minimax/videos/transformation.py`, read
//! 2026-12-04). A task is created at `/v2/video_generation` and polled at
//! `/v2/query/video_generation/{task_id}`, both on the root of the deployment's host, not below
//! the `/v1` chat base. The task status literal is the job status, the spec's `status_map` ends
//! the job. A text prompt is the only input, an input image or video is billed beyond what the
//! create answer shows and is refused. Only a succeeded task carries the billed seconds and the
//! tier it was rendered at.

use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, Nullable, video};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::video_wire::{digits, encode, safe_code, size_of, unsupported, whole_seconds};
use crate::exchange::malformed;
use crate::services::{JobLocation, ServiceImpl};
use crate::spec::SpecService;

const SUBMIT_PATH: &str = "/v2/video_generation";
const QUERY_PATH: [&str; 3] = ["v2", "query", "video_generation"];
const DEFAULT_RESOLUTION: &str = "768P";
const DEFAULT_SECONDS: i64 = 5;
const DEFAULT_RATIO: &str = "16:9";
const QUEUED: &str = "queued";
const SUCCEEDED: &str = "succeeded";
const KNOWN: [&str; 5] = [QUEUED, "running", SUCCEEDED, "failed", "cancelled"];

pub(super) struct MinimaxVideo;

#[derive(Deserialize)]
struct Wire {
    task_id: Option<String>,
    task: Option<Task>,
}

#[derive(Deserialize)]
struct Task {
    id: String,
    model: Option<String>,
    status: String,
    error: Option<TaskError>,
    content: Option<Content>,
    resolution: Option<String>,
    duration: Option<u64>,
    ratio: Option<String>,
}

#[derive(Deserialize)]
struct TaskError {
    code: Option<String>,
}

#[derive(Deserialize)]
struct Content {
    url: Option<String>,
}

/// The reduced `W:H` of a `WIDTHxHEIGHT` size.
fn ratio_of(size: &str) -> Result<String, UpstreamError> {
    let (width, height) = size.split_once('x').ok_or_else(unsupported)?;
    let (width, height) = digits(width)
        .zip(digits(height))
        .filter(|(width, height)| *width > 0 && *height > 0)
        .ok_or_else(unsupported)?;
    let divisor = gcd(width, height);
    Ok(format!("{}:{}", width / divisor, height / divisor))
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The pixel height of a `<digits>P` tier. A tier the engine cannot price from a size (`2K`) is
/// not one the task was asked for, so it is read as an unknown answer.
fn tier_pixels(resolution: &str) -> Option<u64> {
    let number = resolution.strip_suffix('P')?;
    digits(number).map(u64::from)
}

impl ServiceImpl for MinimaxVideo {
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
        let duration = match request.seconds.as_deref() {
            Some(seconds) => whole_seconds(seconds)?,
            None => DEFAULT_SECONDS,
        };
        let ratio = match request.size.as_deref() {
            Some(size) => ratio_of(size)?,
            None => DEFAULT_RATIO.to_owned(),
        };
        Ok(Value::Object(Map::from_iter([
            ("model".to_owned(), Value::String(model)),
            (
                "content".to_owned(),
                json!([{"type": "text", "text": request.prompt}]),
            ),
            (
                "resolution".to_owned(),
                Value::String(DEFAULT_RESOLUTION.to_owned()),
            ),
            ("duration".to_owned(), json!(duration)),
            ("ratio".to_owned(), Value::String(ratio)),
        ])))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        self.job_response(None, wire)
    }

    fn job_response(&self, _job: Option<&str>, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let canonical = match (wire.task, wire.task_id) {
            (Some(task), _) => polled(task)?,
            (None, Some(id)) if !id.is_empty() => video::Video {
                id,
                status: QUEUED.to_owned(),
                object: Some("video".to_owned()),
                model: None,
                size: None,
                seconds: None,
                progress: None,
                completed_at: Nullable::Absent,
                extra: Extra::new(),
            },
            _ => return Err(malformed()),
        };
        encode(&canonical)
    }

    fn absolute_path(&self, _base_path: &str, _model: &str) -> Option<String> {
        Some(SUBMIT_PATH.to_owned())
    }

    fn job_location(&self, job: &str) -> Option<JobLocation> {
        Some(JobLocation {
            segments: QUERY_PATH
                .iter()
                .map(|segment| (*segment).to_owned())
                .chain([job.to_owned()])
                .collect(),
            query: Vec::new(),
        })
    }
}

fn polled(task: Task) -> Result<video::Video, UpstreamError> {
    if task.id.is_empty() || !KNOWN.contains(&task.status.as_str()) {
        return Err(malformed());
    }
    let mut extra = Extra::new();
    let mut seconds = None;
    let mut size = None;
    if task.status == SUCCEEDED {
        let duration = task.duration.filter(|duration| *duration > 0);
        let pixels = task.resolution.as_deref().and_then(tier_pixels);
        let (Some(duration), Some(pixels)) = (duration, pixels) else {
            return Err(malformed());
        };
        seconds = Some(duration.to_string());
        size = task
            .ratio
            .as_deref()
            .and_then(|ratio| size_of(pixels, ratio));
        if let Some(url) = task
            .content
            .and_then(|content| content.url)
            .filter(|url| Url::parse(url).is_ok_and(|parsed| parsed.scheme() == "https"))
        {
            extra.insert("video_url".to_owned(), Value::String(url));
        }
    } else if let Some(code) = task
        .error
        .and_then(|error| error.code)
        .filter(|code| safe_code(code))
    {
        extra.insert("error".to_owned(), json!({"code": code}));
    }
    Ok(video::Video {
        id: task.id,
        status: task.status,
        object: Some("video".to_owned()),
        model: task.model,
        size,
        seconds,
        progress: None,
        completed_at: Nullable::Absent,
        extra,
    })
}
