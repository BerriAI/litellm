//! Volcengine Ark video generation (reference `litellm/llms/volcengine/videos/transformation.py`,
//! read 2026-12-05). A task is created at `{base}/contents/generations/tasks` (the Ark `/api/v3`
//! base) and polled at `.../tasks/{id}`. The create answer carries only the task id; a polled
//! task names its status, and a succeeded one its clip URL, the seconds it rendered and its tier
//! and ratio, which are what is billed.
//!
//! The body leads with the prompt as the only text item and always names a length and a tier,
//! as the reference does (4 seconds and 720p when the request names neither, Ark's own default
//! length is chosen by the vendor and would be unbounded at admission). A size maps to the Ark
//! ratio nearest in log distance and to the tier whose 16:9 frame has the nearest pixel count.
//! Refused before sending: a size whose nearest tier is 4k (the catalog prices it under a label
//! the engine does not derive from a size), any other request field (the reference's reference
//! images, frames, tools and callback URL either take a client address or move the price), and
//! remix, edit and extension (a video input is billed per token at another rate).

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, Nullable, video};
use serde::Deserialize;
use serde_json::{Map, Number, Value, json};
use url::Url;

use super::video_wire::{digits, encode, safe_code, size_of, unsupported, whole_seconds};
use crate::exchange::{malformed, sent_failure};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const DEFAULT_SECONDS: i64 = 4;
const DEFAULT_RESOLUTION: &str = "720p";
const QUEUED: &str = "queued";
const SUCCEEDED: &str = "succeeded";
const KNOWN: [&str; 6] = [
    QUEUED,
    "running",
    SUCCEEDED,
    "failed",
    "cancelled",
    "expired",
];
const RATIOS: [(u32, u32); 6] = [(16, 9), (9, 16), (4, 3), (3, 4), (1, 1), (21, 9)];
/// The tiers a size may map to, by the shortest side of their frame; 4k (2160) is refused.
const TIERS: [(&str, u32); 4] = [("480p", 480), ("720p", 720), ("1080p", 1080), ("4k", 2160)];
const REFUSED_TIER: &str = "4k";
const TIER_FRAME_ASPECT: f64 = 16.0 / 9.0;

pub(super) struct VolcengineVideo;

#[derive(Deserialize)]
struct Wire {
    id: Option<String>,
    status: Option<String>,
    model: Option<String>,
    error: Option<TaskError>,
    content: Option<Content>,
    resolution: Option<String>,
    ratio: Option<String>,
    duration: Option<Number>,
}

#[derive(Deserialize)]
struct TaskError {
    code: Option<String>,
}

#[derive(Deserialize)]
struct Content {
    video_url: Option<String>,
}

fn dimensions(size: &str) -> Result<(f64, f64), UpstreamError> {
    let (width, height) = size.split_once('x').ok_or_else(unsupported)?;
    let (width, height) = digits(width)
        .zip(digits(height))
        .filter(|(width, height)| *width > 0 && *height > 0)
        .ok_or_else(unsupported)?;
    Ok((f64::from(width), f64::from(height)))
}

/// The Ark ratio and tier of a `WIDTHxHEIGHT` size.
fn size_fields(size: &str) -> Result<(String, &'static str), UpstreamError> {
    let (width, height) = dimensions(size)?;
    let ratio_distance = |(ratio_width, ratio_height): &(u32, u32)| {
        (width * f64::from(*ratio_height) / (height * f64::from(*ratio_width)))
            .ln()
            .abs()
    };
    let (ratio_width, ratio_height) = RATIOS
        .iter()
        .min_by(|a, b| ratio_distance(a).total_cmp(&ratio_distance(b)))
        .ok_or_else(unsupported)?;
    let tier_distance = |(_, side): &(&str, u32)| {
        (width * height / (f64::from(*side).powi(2) * TIER_FRAME_ASPECT))
            .ln()
            .abs()
    };
    let (tier, _) = TIERS
        .iter()
        .min_by(|a, b| tier_distance(a).total_cmp(&tier_distance(b)))
        .ok_or_else(unsupported)?;
    if *tier == REFUSED_TIER {
        return Err(unsupported());
    }
    Ok((format!("{ratio_width}:{ratio_height}"), tier))
}

/// The shortest side of a tier the engine prices from a size; any other tier label is an answer
/// the engine cannot bill.
fn tier_pixels(resolution: &str) -> Option<u64> {
    TIERS
        .iter()
        .find(|(tier, _)| *tier != REFUSED_TIER && resolution.eq_ignore_ascii_case(tier))
        .map(|(_, side)| u64::from(*side))
}

impl ServiceImpl for VolcengineVideo {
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
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(model)),
            (
                "content".to_owned(),
                json!([{"type": "text", "text": request.prompt}]),
            ),
        ]);
        match request.size.as_deref() {
            Some(size) => {
                let (ratio, resolution) = size_fields(size)?;
                wire.insert("ratio".to_owned(), Value::String(ratio));
                wire.insert(
                    "resolution".to_owned(),
                    Value::String(resolution.to_owned()),
                );
            }
            None => {
                wire.insert(
                    "resolution".to_owned(),
                    Value::String(DEFAULT_RESOLUTION.to_owned()),
                );
            }
        }
        wire.insert("duration".to_owned(), json!(duration));
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        self.job_response(None, wire)
    }

    fn job_response(&self, _job: Option<&str>, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let Some(id) = wire.id.filter(|id| !id.is_empty()) else {
            return Err(sent_failure(UpstreamErrorClass::BadRequest));
        };
        let Some(status) = wire.status else {
            return encode(&video::Video {
                id,
                status: QUEUED.to_owned(),
                object: Some("video".to_owned()),
                model: None,
                size: None,
                seconds: None,
                progress: None,
                completed_at: Nullable::Absent,
                extra: Extra::new(),
            });
        };
        if !KNOWN.contains(&status.as_str()) {
            return Err(malformed());
        }
        let mut extra = Extra::new();
        let mut seconds = None;
        let mut size = None;
        if status == SUCCEEDED {
            let duration = wire
                .duration
                .filter(|duration| duration.as_f64().is_some_and(|value| value > 0.0));
            let pixels = wire.resolution.as_deref().and_then(tier_pixels);
            let (Some(duration), Some(pixels)) = (duration, pixels) else {
                return Err(malformed());
            };
            seconds = Some(duration.to_string());
            size = wire
                .ratio
                .as_deref()
                .and_then(|ratio| size_of(pixels, ratio))
                .or_else(|| size_of(pixels, "1:1"));
            if let Some(url) = wire
                .content
                .and_then(|content| content.video_url)
                .filter(|url| Url::parse(url).is_ok_and(|parsed| parsed.scheme() == "https"))
            {
                extra.insert("video_url".to_owned(), Value::String(url));
            }
        } else if let Some(code) = wire
            .error
            .and_then(|error| error.code)
            .filter(|code| safe_code(code))
        {
            extra.insert("error".to_owned(), json!({"code": code}));
        }
        encode(&video::Video {
            id,
            status,
            object: Some("video".to_owned()),
            model: wire.model,
            size,
            seconds,
            progress: None,
            completed_at: Nullable::Absent,
            extra,
        })
    }
}
