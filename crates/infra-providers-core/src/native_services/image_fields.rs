//! OpenAI-shaped image services whose vendor takes only part of the OpenAI field set: the
//! request and the answer are the OpenAI wire, and a canonical field outside the vendor's list is
//! refused before anything is sent, never dropped. References (read 2026-12-05):
//! `litellm/llms/cometapi/image_generation`, `litellm/llms/modelscope/image_generation`,
//! `litellm/llms/edenai/image_generation` and `litellm/llms/hosted_vllm/image_edit`.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use serde_json::Value;

use crate::exchange::refused;
use crate::services::{IMAGE_FIELDS, ServiceImpl};
use crate::spec::SpecService;

/// The fields every image request carries, besides the vendor's own list.
const ALWAYS: [&str; 2] = ["model", "prompt"];

pub(super) struct ImageFields {
    pub(super) service: SpecService,
    /// The canonical fields the vendor takes besides `model` and `prompt`.
    pub(super) fields: &'static [&'static str],
}

impl ImageFields {
    /// `request` as it is when every field it names is one the vendor takes.
    fn checked(&self, request: Value) -> Result<Value, UpstreamError> {
        let Value::Object(fields) = &request else {
            return Err(refused(UpstreamErrorClass::BadRequest));
        };
        let taken = fields
            .keys()
            .all(|name| ALWAYS.contains(&name.as_str()) || self.fields.contains(&name.as_str()));
        if !taken {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        Ok(request)
    }
}

impl ServiceImpl for ImageFields {
    fn service(&self) -> SpecService {
        self.service
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        self.checked(request)
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        Ok(wire)
    }

    fn form_fields(&self, fields: Value) -> Result<Value, UpstreamError> {
        self.checked(fields)
    }

    /// An edit carries its images and no mask.
    fn edit_parts(&self) -> &'static [&'static str] {
        &IMAGE_FIELDS
    }
}
