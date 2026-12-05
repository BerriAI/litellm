//! Hosted vLLM (vLLM-Omni) video generation (reference
//! `litellm/llms/hosted_vllm/videos/transformation.py`, read 2026-12-05): the OpenAI videos API at
//! `{server}/v1/videos`, created with a multipart form instead of JSON, polled and downloaded at
//! the OpenAI routes. The answers are the OpenAI video object.
//!
//! Only `model`, `prompt`, `seconds` and `size` are sent. Refused before sending, unlike the
//! reference: the vLLM-Omni fields (`num_frames`, `fps`, `width`, `height` and the rest change
//! the clip's length and size outside what admission bounded), the image, video and audio
//! references (the server would fetch the client's address), an input reference, and remix,
//! edit and extension.

use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::video;
use serde_json::{Map, Value};

use super::video_wire::{digits, encode, unsupported, whole_seconds};
use crate::exchange::malformed;
use crate::services::ServiceImpl;
use crate::spec::SpecService;

pub(super) struct HostedVllmVideo;

/// A `WIDTHxHEIGHT` size of positive whole numbers.
fn is_size(size: &str) -> bool {
    size.split_once('x').is_some_and(|(width, height)| {
        digits(width)
            .zip(digits(height))
            .is_some_and(|(width, height)| width > 0 && height > 0)
    })
}

impl ServiceImpl for HostedVllmVideo {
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
        let mut fields = Map::from_iter([
            ("model".to_owned(), Value::String(model)),
            ("prompt".to_owned(), Value::String(request.prompt)),
        ]);
        if let Some(seconds) = request.seconds {
            whole_seconds(&seconds)?;
            fields.insert("seconds".to_owned(), Value::String(seconds));
        }
        if let Some(size) = request.size {
            if !is_size(&size) {
                return Err(unsupported());
            }
            fields.insert("size".to_owned(), Value::String(size));
        }
        Ok(Value::Object(fields))
    }

    fn form_request(&self, request: &Value) -> Result<Option<Value>, UpstreamError> {
        self.request(request.clone()).map(Some)
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let canonical: video::Video = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        if canonical.id.is_empty() {
            return Err(malformed());
        }
        encode(&canonical)
    }

    fn serves_content(&self) -> bool {
        true
    }
}
