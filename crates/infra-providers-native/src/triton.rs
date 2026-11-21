//! NVIDIA Triton Inference Server, the generate extension
//! (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/protocol/extension_generate.html,
//! read 2026-11-21): `POST v2/models/${MODEL}/generate` takes `{"text_input", "parameters"}` and
//! answers `{"model_name", "model_version", "text_output"}`; the parameters are model specific and
//! the protocol names none. The gateway therefore maps no request parameter: the `parameters`
//! object is the deployment's, written by its administrator as the `parameters` provider
//! parameter, and the output cap lives there, so the cap is not enforced as far as the gateway
//! knows. The protocol defines no authentication, a bearer key is sent for a server behind a proxy
//! that wants one. Streaming (`generate_stream`), `infer` and embeddings are not served, only
//! text completion is.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::rest::{
    Attempt, Backend, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    header_credentials, json_of, malformed, refused, sent_failure,
};

pub const PROVIDER_ID: &str = "triton";
/// Deployment parameter: the JSON object sent as `parameters` of every call.
pub const PARAM_PARAMETERS: &str = "parameters";
const JSON: &str = "application/json";

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    text_output: Option<String>,
    #[serde(default)]
    error: Option<Value>,
}

struct Triton;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(Triton))
}

/// The deployment's `parameters`: an object of strings, numbers and booleans, the types the
/// protocol allows. A misconfigured deployment is the gateway's failure, never the tenant's.
fn parameters(raw: Option<&String>) -> Result<Option<Map<String, Value>>, UpstreamError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let invalid = || {
        tracing::error!("triton_parameters_are_not_an_object_of_scalars");
        refused(UpstreamErrorClass::Server)
    };
    match serde_json::from_str::<Value>(raw).map_err(|_| invalid())? {
        Value::Object(map)
            if map
                .values()
                .all(|v| v.is_string() || v.is_number() || v.is_boolean())
                && !map.contains_key("stream") =>
        {
            Ok(Some(map))
        }
        _ => Err(invalid()),
    }
}

fn generate_url(base: &url::Url, model: &str) -> Result<url::Url, UpstreamError> {
    if model.is_empty() || model == "." || model == ".." {
        return Err(refused(UpstreamErrorClass::BadRequest));
    }
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| refused(UpstreamErrorClass::Server))?
        .pop_if_empty()
        .extend(["v2", "models", model, "generate"]);
    Ok(url)
}

impl Backend for Triton {
    fn id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(header_credentials(
            "authorization",
            format!("Bearer {}", key.expose()),
        ))
    }

    fn supported(&self) -> &'static [&'static str] {
        &[]
    }

    fn serves_chat(&self) -> bool {
        false
    }

    fn enforces_cap(&self) -> bool {
        false
    }

    fn generate<'a>(
        &'a self,
        rest: &'a Rest,
        attempt: &'a Attempt<'a>,
        job: Job<'a>,
    ) -> BoxFuture<'a, Result<String, UpstreamError>> {
        Box::pin(async move {
            let parameters = parameters(attempt.deployment.provider_params.get(PARAM_PARAMETERS))?;
            let mut body = json!({"text_input": job.prompt});
            if let Some(parameters) = parameters {
                body["parameters"] = Value::Object(parameters);
            }
            let request = Request {
                method: Method::POST,
                url: generate_url(attempt.deployment.base_url, job.model)?,
                content_type: Some(JSON),
                headers: Vec::new(),
                body: serde_json::to_vec(&body)
                    .map_err(|_| refused(UpstreamErrorClass::Server))?
                    .into(),
            };
            let bytes = rest.exchange(attempt, request, MAX_RESPONSE_BYTES).await?;
            let reply: Reply = serde_json::from_value(json_of(&bytes)?).map_err(|_| malformed())?;
            match (reply.error, reply.text_output) {
                (None | Some(Value::Null), Some(text)) => Ok(text),
                (None | Some(Value::Null), None) => Err(malformed()),
                (Some(_), _) => {
                    tracing::debug!("triton_error_in_a_response_body");
                    Err(sent_failure(UpstreamErrorClass::Server))
                }
            }
        })
    }
}
