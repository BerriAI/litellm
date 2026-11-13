//! The `posthog` driver (§8.19.2 A): an `$ai_generation` (or `$ai_embedding`) event per usage
//! event, posted to PostHog's batch endpoint with the project key in the body. The event
//! carries its own `uuid`, so PostHog drops a redelivery. A person is identified only when the
//! destination asks for it and is not the platform's own: otherwise the event is anonymous.

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, invalid, join, missing_secret,
    post, runs, secret,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    #[serde(default)]
    identify_end_users: bool,
}

#[derive(Debug, Clone)]
pub struct PosthogConfig {
    pub endpoint: Url,
    pub identify_end_users: bool,
}

impl PosthogConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if wire.identify_end_users && matches!(scope, IntegrationScope::Global) {
            return Err(invalid("identify_end_users"));
        }
        Ok(PosthogConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            identify_end_users: wire.identify_end_users,
        })
    }
}

fn properties(run: &Run) -> Value {
    let mut fields = Map::from_iter([
        ("$ai_model".to_owned(), json!(run.model)),
        ("$ai_provider".to_owned(), json!(run.provider)),
        ("$ai_input_tokens".to_owned(), json!(run.prompt_tokens)),
        ("$ai_total_cost_usd".to_owned(), run.cost_number()),
        ("$ai_latency".to_owned(), json!(run.latency_seconds())),
        ("$ai_trace_id".to_owned(), json!(run.uuid7("trace"))),
        ("$ai_span_id".to_owned(), json!(run.uuid7("span"))),
        ("litellm_request_id".to_owned(), json!(run.request_id)),
    ]);
    if !run.embedding {
        fields.insert("$ai_output_tokens".to_owned(), json!(run.completion_tokens));
    }
    if let Some(messages) = &run.messages {
        fields.insert("$ai_input".to_owned(), messages.clone());
    }
    if let (Some(response), false) = (&run.response, run.embedding) {
        fields.insert("$ai_output_choices".to_owned(), response.clone());
    }
    if let Some(session) = &run.session_id {
        fields.insert("$ai_session_id".to_owned(), json!(session));
    }
    if let Some(class) = run.error_class {
        fields.insert("$ai_is_error".to_owned(), json!(true));
        fields.insert("$ai_error".to_owned(), json!(class));
    }
    Value::Object(fields)
}

/// The PostHog event of `run`. A person is identified only when `identify` is set and the run has an
/// end user, otherwise the event is anonymous: keyed by its trace and without a person profile.
pub fn event(run: &Run, identify: bool) -> Value {
    let identified = run.end_user.as_deref().filter(|_| identify);
    let mut properties = properties(run);
    if let (None, Value::Object(fields)) = (identified, &mut properties) {
        fields.insert("$process_person_profile".to_owned(), json!(false));
    }
    json!({
        "event": if run.embedding { "$ai_embedding" } else { "$ai_generation" },
        "distinct_id": identified.map_or_else(|| run.uuid7("trace"), str::to_owned),
        "uuid": run.uuid7("event"),
        "timestamp": run.end.to_string(),
        "properties": properties,
    })
}

pub struct PosthogDriver;

impl PosthogDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = PosthogConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let key = secret(&cx.cfg.secrets, API_KEY)?;
    let events: Vec<Value> = selected
        .iter()
        .map(|(_, run)| event(run, config.identify_end_users))
        .collect();
    post(
        cx,
        Method::POST,
        &join(&config.endpoint, "batch/"),
        &[],
        &json!({ "api_key": key, "batch": events }),
    )
    .await
}

impl IntegrationDriver for PosthogDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Posthog
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: BATCH_EVENTS,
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
            PosthogConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
