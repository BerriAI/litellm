//! Requests the inline tests prepare, sent to a deployment that is never called

use futures_util::FutureExt;
use serde_json::Value;

use litellm_secret_value::SecretValue;

use crate::{
    Error,
    prepare::{self, PreparedCall},
    types::{CatalogFacts, DecisionsBody, DecisionsRequest, DeploymentCapabilities},
};

pub(crate) fn systemone(body: Value) -> DecisionsBody {
    DecisionsBody::SystemOne(serde_json::from_value(body).unwrap())
}

pub(crate) fn openai(body: Value) -> DecisionsBody {
    DecisionsBody::OpenAi(serde_json::from_value(body).unwrap())
}

pub(crate) fn request(model: &str, body: DecisionsBody) -> DecisionsRequest {
    DecisionsRequest {
        body,
        model: model.to_owned(),
        custom_llm_provider: None,
        api_base: Some("http://127.0.0.1:1".to_owned()),
        api_key: Some(SecretValue::new("test-key")),
        extra_headers: Vec::new(),
        provider_specific_header: None,
        timeout: None,
        connect_timeout: None,
        caller_drop_params: false,
        drop_params: false,
        deployment: DeploymentCapabilities::default(),
        catalog: CatalogFacts::default(),
        vertex: Default::default(),
        pricing: None,
    }
}

pub(crate) fn prepared(request: DecisionsRequest) -> Result<PreparedCall, Error> {
    let (provider, upstream_model) = prepare::provider(&request)?;
    prepare::prepare(request, provider, upstream_model, &|_: &str| None, None)
        .now_or_never()
        .expect("nothing to wait for without a host")
}
