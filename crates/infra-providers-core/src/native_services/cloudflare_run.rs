use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use serde_json::Value;

use crate::exchange::malformed;
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const MODEL_ROOT: &str = "@cf/";
const DEFAULT_OWNER: &str = "@cf/cloudflare/";

pub(super) struct CloudflareRun(pub(super) SpecService);

fn canonical(model: &str) -> String {
    if model.starts_with(MODEL_ROOT) {
        model.to_owned()
    } else {
        format!("{DEFAULT_OWNER}{model}")
    }
}

fn unwrapped(value: Value) -> Value {
    let inner = match &value {
        Value::Object(map) if !map.contains_key("answers") => map
            .get("result")
            .filter(|result| result.is_object())
            .cloned(),
        _ => None,
    };
    inner.unwrap_or(value)
}

impl ServiceImpl for CloudflareRun {
    fn service(&self) -> SpecService {
        self.0
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        Ok(request)
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let value: Value = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        serde_json::to_vec(&unwrapped(value))
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn model_segments(&self, model: &str) -> Vec<String> {
        canonical(model).split('/').map(str::to_owned).collect()
    }

    fn request_model(&self, model: &str) -> String {
        model.rsplit('/').next().unwrap_or(model).to_owned()
    }
}
