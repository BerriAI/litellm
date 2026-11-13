//! The `promptlayer` driver (§8.19.2 A): a `track-request` for every successful call, then a
//! `track-metadata` for the request id PromptLayer answered with. PromptLayer reads its key from
//! the body, so that is the one place the key goes. `track-request` has no idempotency key, so
//! a failure of the second call is parked instead of retried, a retry would log the call twice.
//! The legacy name `prompt_layer` was a documentation typo and is not an alias.

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_LINGER, base_url, call, invalid, join, missing_secret, named,
    outcome, permanent, post, request, runs, secret,
};

pub const CONSUMED: [EventKind; 1] = [EventKind::Usage];
const MAX_EVENTS: usize = 1;
const TRACK_REQUEST: &str = "rest/track-request";
const TRACK_METADATA: &str = "rest/track-metadata";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
}

#[derive(Debug, Clone)]
pub struct PromptlayerConfig {
    pub endpoint: Url,
}

impl PromptlayerConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        Ok(PromptlayerConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
        })
    }
}

pub fn track_request(run: &Run, key: &str) -> Value {
    json!({
        "function_name": "openai.ChatCompletion.create",
        "kwargs": { "model": run.model, "messages": run.input_messages() },
        "tags": [],
        "request_response": run.response.clone().unwrap_or_else(|| json!({})),
        "request_start_time": run.start.as_second(),
        "request_end_time": run.end.as_second(),
        "api_key": key,
    })
}

pub fn track_metadata(run: &Run, request_id: &Value, key: &str) -> Value {
    json!({
        "request_id": request_id,
        "api_key": key,
        "metadata": { "litellm_request_id": run.request_id, "provider": run.provider },
    })
}

pub struct PromptlayerDriver;

impl PromptlayerDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn log_one(
    cx: &DeliveryCx<'_>,
    config: &PromptlayerConfig,
    run: &Run,
    key: &str,
) -> Result<(), DeliveryError> {
    let answer = call(
        cx,
        request(
            Method::POST,
            &join(&config.endpoint, TRACK_REQUEST),
            &[],
            &track_request(run, key),
        )?,
    )
    .await?;
    outcome(&answer, cx.now)?;
    let reply: Value = serde_json::from_slice(&answer.body).unwrap_or(Value::Null);
    if reply.get("success").and_then(Value::as_bool) != Some(true) {
        return Err(DeliveryError::PermanentEvent { index: None });
    }
    let Some(request_id) = reply.get("request_id").filter(|id| !id.is_null()) else {
        return Err(permanent("track_request_without_id"));
    };
    post(
        cx,
        Method::POST,
        &join(&config.endpoint, TRACK_METADATA),
        &[],
        &track_metadata(run, request_id, key),
    )
    .await
    .map_err(|_| permanent("track_metadata_failed"))
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = PromptlayerConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let key = secret(&cx.cfg.secrets, API_KEY)?;
    for (index, run) in &selected {
        log_one(cx, &config, run, key)
            .await
            .map_err(|error| named(error, *index))?;
    }
    Ok(())
}

impl IntegrationDriver for PromptlayerDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Promptlayer
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: MAX_EVENTS,
            max_bytes: BATCH_BYTES,
            max_linger: BATCH_LINGER,
        }
    }

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, batch))
    }

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move {
            PromptlayerConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
