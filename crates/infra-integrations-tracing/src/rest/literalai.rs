//! The `literalai` driver (§8.19.2 A): one `ingestStep` mutation per usage event, all of a batch
//! in one GraphQL request. Literal AI answers `200` with an `errors` array or a step whose `ok`
//! is false when it refuses a step, so the answer is read for that and a refused step is named by
//! its position. Step ids come from the event, a redelivered step overwrites itself.

use futures_util::future::BoxFuture;
use http::Method;
use jiff::Timestamp;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::egress::EgressResponse;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_EVENTS, BATCH_LINGER, base_url, call, invalid, is_token, join,
    missing_secret, outcome, plain_header, request, runs, secret, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
const MAX_ENVIRONMENT: usize = 64;

const VARIABLES: [(&str, &str); 16] = [
    ("id", "String!"),
    ("threadId", "String"),
    ("rootRunId", "String"),
    ("type", "StepType"),
    ("startTime", "DateTime"),
    ("endTime", "DateTime"),
    ("error", "String"),
    ("input", "Json"),
    ("output", "Json"),
    ("metadata", "Json"),
    ("parentId", "String"),
    ("name", "String"),
    ("tags", "[String!]"),
    ("generation", "GenerationPayloadInput"),
    ("scores", "[ScorePayloadInput!]"),
    ("attachments", "[AttachmentPayloadInput!]"),
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    environment: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LiteralAiConfig {
    pub endpoint: Url,
    pub environment: Option<String>,
}

impl LiteralAiConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if wire
            .environment
            .as_deref()
            .is_some_and(|name| !is_token(name, MAX_ENVIRONMENT))
        {
            return Err(invalid("environment"));
        }
        Ok(LiteralAiConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            environment: wire.environment,
        })
    }
}

fn step(run: &Run) -> Map<String, Value> {
    let mut generation = json!({
        "inputTokenCount": run.prompt_tokens,
        "outputTokenCount": run.completion_tokens,
        "tokenCount": run.total_tokens(),
        "provider": run.provider,
        "model": run.model,
        "duration": run.latency_seconds(),
    });
    if let Value::Object(fields) = &mut generation {
        if run.messages.is_some() {
            fields.insert("messages".to_owned(), json!(run.input_messages()));
        }
        if let Some(reply) = run.output_messages().into_iter().next() {
            fields.insert("messageCompletion".to_owned(), reply);
        }
    }
    let mut step = Map::from_iter([
        ("id".to_owned(), json!(run.uuid7("step"))),
        ("type".to_owned(), json!("llm")),
        ("name".to_owned(), json!(run.model)),
        ("startTime".to_owned(), json!(run.start.to_string())),
        ("endTime".to_owned(), json!(run.end.to_string())),
        (
            "metadata".to_owned(),
            json!({ "request_id": run.request_id, "event_id": run.event_id.to_string() }),
        ),
        ("tags".to_owned(), json!(run.tags)),
        ("generation".to_owned(), generation),
    ]);
    if let Some(session) = &run.session_id {
        step.insert("threadId".to_owned(), json!(session));
    }
    if let Some(class) = run.error_class {
        step.insert("error".to_owned(), json!(class));
    }
    step
}

fn mutation(steps: usize) -> String {
    let declared: String = (0..steps)
        .flat_map(|index| {
            VARIABLES
                .iter()
                .map(move |(name, kind)| format!("${name}_{index}: {kind}\n"))
        })
        .collect();
    let ingested: String = (0..steps)
        .map(|index| {
            let arguments: String = VARIABLES
                .iter()
                .map(|(name, _)| format!("{name}: ${name}_{index}\n"))
                .collect();
            format!("step{index}: ingestStep(\n{arguments}) {{\nok\nmessage\n}}\n")
        })
        .collect();
    format!("mutation AddStep({declared}) {{\n{ingested}}}")
}

fn variables(steps: &[Map<String, Value>]) -> Value {
    steps
        .iter()
        .enumerate()
        .flat_map(|(index, step)| {
            step.iter()
                .map(move |(name, value)| (format!("{name}_{index}"), value.clone()))
        })
        .collect::<Map<String, Value>>()
        .into()
}

fn step_index(path: &Value) -> Option<usize> {
    path.get(0)?.as_str()?.strip_prefix("step")?.parse().ok()
}

/// The refusal in a `200` answer: `None` when Literal AI took every step, otherwise the index
/// into the sent steps of the first one it named, if it named one.
fn refusal(body: &Value) -> Option<Option<usize>> {
    let errors = body.get("errors").and_then(Value::as_array);
    if let Some(first) = errors.and_then(|errors| errors.first()) {
        return Some(first.get("path").and_then(step_index));
    }
    let data = body.get("data")?.as_object()?;
    data.iter()
        .filter(|(_, result)| result.get("ok") == Some(&Value::Bool(false)))
        .map(|(alias, _)| step_index(&json!([alias])))
        .min()
        .or_else(|| {
            data.values()
                .any(|result| result.get("ok") == Some(&Value::Bool(false)))
                .then_some(None)
        })
}

fn accepted(
    answer: &EgressResponse,
    now: Timestamp,
    selected: &[(usize, Run)],
) -> Result<(), DeliveryError> {
    outcome(answer, now)?;
    let Ok(body) = serde_json::from_slice::<Value>(&answer.body) else {
        return Err(DeliveryError::Retryable { retry_after: None });
    };
    match refusal(&body) {
        None => Ok(()),
        Some(sent) => Err(DeliveryError::PermanentEvent {
            index: sent
                .and_then(|at| selected.get(at))
                .map(|(index, _)| *index),
        }),
    }
}

pub struct LiteralAiDriver;

impl LiteralAiDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config = LiteralAiConfig::parse(&cx.cfg.config, &cx.cfg.scope)
        .map_err(|error| config_failure(&error))?;
    let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
    if selected.is_empty() {
        return Ok(());
    }
    let mut headers = vec![
        secret_header("x-api-key", "", secret(&cx.cfg.secrets, API_KEY)?)?,
        plain_header("x-client-name", "litellm")?,
    ];
    if let Some(environment) = &config.environment {
        headers.push(plain_header("x-env", environment)?);
    }
    let steps: Vec<Map<String, Value>> = selected.iter().map(|(_, run)| step(run)).collect();
    let body = json!({ "query": mutation(steps.len()), "variables": variables(&steps) });
    let answer = call(
        cx,
        request(
            Method::POST,
            &join(&config.endpoint, "api/graphql"),
            &headers,
            &body,
        )?,
    )
    .await?;
    accepted(&answer, cx.now, &selected)
}

impl IntegrationDriver for LiteralAiDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Literalai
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
            LiteralAiConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_secret(&cx.cfg.secrets, &[API_KEY]) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
