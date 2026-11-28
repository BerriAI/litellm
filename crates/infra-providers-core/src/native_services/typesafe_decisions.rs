use bytes::Bytes;
use litellm_domain::decisions::ir::{IrRequest, images_as_assets};
use litellm_ports::provider::UpstreamError;
use serde_json::Value;

use crate::services::ServiceImpl;
use crate::spec::SpecService;

pub(super) struct TypesafeDecisions;

impl ServiceImpl for TypesafeDecisions {
    fn service(&self) -> SpecService {
        SpecService::Decisions
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        Ok(request)
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        Ok(wire)
    }

    fn decisions_request(&self, request: IrRequest) -> IrRequest {
        images_as_assets(request)
    }
}
