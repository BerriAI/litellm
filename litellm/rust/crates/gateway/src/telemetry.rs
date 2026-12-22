//! The gateway's side of `litellm-telemetry`, the proxy's `TelemetryMiddleware` and
//! `TelemetryAttemptLogger`: [`record`] times each LLM, MCP and A2A request and, once its body is
//! sent, joins it with the provider attempts the callback saw for the same call id. Built only when
//! `LITELLM_TELEMETRY_GROUPS` turns groups on, and flushed every [`FLUSH_INTERVAL`] and at
//! shutdown.
//!
//! The gateway records only the requests it answers. In front of Python, the proxy records the
//! requests it is handed, under its own instance id.

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{Request, State},
    http::{Method, header},
    middleware::Next,
    response::Response,
};
use futures_util::future::BoxFuture;
use litellm_callbacks::{
    Activation, Callback, Field, FieldSet, Hook, HookInput, HookOutput, Manifest, Selection,
    Subscription,
};
use litellm_core_utils::{billable_route, get_llm_provider_logic::LlmProviders};
use litellm_http::ClientVariant;
use litellm_telemetry::{
    AttemptRecord, COLLECTOR_URL, DEFAULT_MAX_ROWS, DeploymentHasher, FLUSH_INTERVAL, HttpExporter,
    Message, RequestRecord, StatusClass, Telemetry, TelemetryGroup, TelemetryParts, TokenCounts,
    count_blocks, system_clock,
};
use parking_lot::Mutex;
use serde::Deserialize;
use tokio::sync::watch;

use crate::{Error, Resources, callbacks::Registered, middleware::CallId, periodic::PeriodicJob};

const LITELLM_VERSION: &str = "1.116.0";
const NAME: &str = "litellm_telemetry";
/// How long a finished request waits for its successful attempt to be logged before it is
/// recorded with what was seen, as `LITELLM_TELEMETRY_SETTLE_TIMEOUT_SECONDS` defaults to.
const SETTLE_TIMEOUT: Duration = Duration::from_secs(2);
/// How long shutdown waits for the last report, so an unreachable collector cannot hold it up.
const LAST_FLUSH_DEADLINE: Duration = Duration::from_secs(3);
/// What a provider name outside LiteLLM's own list is reported as, since an operator can choose it.
const OTHER_PROVIDER: &str = "other";

/// What one provider attempt of a request ended with.
#[derive(Clone, Debug)]
struct Observation {
    attempt: AttemptRecord,
    succeeded: bool,
    tokens: TokenCounts,
    litellm_cache_hit: bool,
}

/// The attempts logged so far for one request's call id.
struct Observed {
    attempts: Mutex<Vec<Observation>>,
    succeeded: watch::Sender<bool>,
    blocks_counted: Mutex<Option<Option<litellm_telemetry::BlockCounts>>>,
}

impl Default for Observed {
    fn default() -> Self {
        Self {
            attempts: Mutex::default(),
            succeeded: watch::Sender::new(false),
            blocks_counted: Mutex::default(),
        }
    }
}

impl Observed {
    async fn settle(&self, within: Duration) {
        let mut succeeded = self.succeeded.subscribe();
        let _ = tokio::time::timeout(within, succeeded.wait_for(|succeeded| *succeeded)).await;
    }

    /// The attempt that settled the request: the last that succeeded, else the last.
    fn settled_by(&self) -> (Option<Observation>, u64) {
        let attempts = self.attempts.lock();
        let provider_calls = attempts
            .iter()
            .filter(|observation| !observation.litellm_cache_hit)
            .count() as u64;
        let last = attempts
            .iter()
            .rev()
            .find(|observation| observation.succeeded)
            .or_else(|| attempts.last())
            .cloned();
        (last, provider_calls)
    }
}

/// The process's telemetry, the requests in flight it is joining attempts to, and the job that
/// flushes it.
pub struct GatewayTelemetry {
    telemetry: Arc<Telemetry>,
    in_flight: Mutex<HashMap<String, Arc<Observed>>>,
    manifest: Manifest,
    flush: PeriodicJob,
}

impl GatewayTelemetry {
    /// `None` when the environment turns no group on, names groups it cannot read, or keeps
    /// reports at the operator's own destination, and while there is no collector to send to.
    pub fn start(resources: &Resources) -> Result<Option<Arc<Self>>, Error> {
        let consent = match litellm_telemetry::consent_from(&*resources.environment) {
            Ok(consent) => consent,
            Err(error) => {
                tracing::warn!(error = %litellm_error::Report::new(&error), "telemetry: leaving it off");
                return Ok(None);
            }
        };
        if consent.is_off() {
            return Ok(None);
        }
        let Some(collector) = COLLECTOR_URL else {
            tracing::warn!(
                "telemetry: groups are on but LiteLLM has no collector yet, leaving it off"
            );
            return Ok(None);
        };
        let client = resources
            .core
            .pool
            .client(&resources.http, ClientVariant::NoRedirect)?;
        let Some(telemetry) = Telemetry::new(TelemetryParts {
            consent,
            litellm_version: LITELLM_VERSION.to_owned(),
            exporter: Box::new(HttpExporter::new(client, collector)),
            hasher: DeploymentHasher::random(),
            clock: system_clock,
            max_rows: DEFAULT_MAX_ROWS,
        }) else {
            return Ok(None);
        };
        Ok(Some(Arc::new(Self::over(telemetry, FLUSH_INTERVAL))))
    }

    fn over(telemetry: Arc<Telemetry>, flush_every: Duration) -> Self {
        let counts_blocks = telemetry.allows(TelemetryGroup::EventDetails);
        let flushed = telemetry.clone();
        Self {
            manifest: Manifest {
                selection: Selection {
                    activation: Activation::Required,
                    opt_out_by: vec![],
                    ..Selection::with_name(NAME)
                },
                subscriptions: [Subscription {
                    reads: FieldSet::of(&[Field::StandardLoggingPayload]),
                    ..Subscription::on(Hook::AttemptEnded)
                }]
                .into_iter()
                .chain(counts_blocks.then(|| Subscription {
                    reads: FieldSet::of(&[Field::RequestBody]),
                    ..Subscription::on(Hook::PreCall)
                }))
                .collect(),
                has_request_state: false,
            },
            telemetry,
            in_flight: Mutex::default(),
            flush: PeriodicJob::start(flush_every, move || {
                let telemetry = flushed.clone();
                async move { telemetry.flush().await }
            }),
        }
    }

    pub(crate) fn to_registered(self: &Arc<Self>) -> Registered {
        Registered::from(self.to_registered_callback())
    }

    fn to_registered_callback(self: &Arc<Self>) -> Arc<dyn litellm_callbacks::ErasedCallback> {
        Arc::new(Logging(self.clone()))
    }

    /// Sends the open window one last time, giving up after [`LAST_FLUSH_DEADLINE`].
    pub async fn close(&self) {
        let _ = tokio::time::timeout(LAST_FLUSH_DEADLINE, self.flush.close()).await;
    }

    fn begin(&self, call_id: &str) -> Arc<Observed> {
        self.in_flight
            .lock()
            .entry(call_id.to_owned())
            .or_default()
            .clone()
    }

    fn observed(&self, call_id: &str) -> Option<Arc<Observed>> {
        self.in_flight.lock().get(call_id).cloned()
    }

    fn end(&self, call_id: &str) {
        self.in_flight.lock().remove(call_id);
    }

    fn pre_call(&self, input: &HookInput) -> HookOutput {
        let Some(observed) = input
            .call
            .as_ref()
            .and_then(|call| self.observed(&call.ids.call_id))
        else {
            return Ok(None);
        };
        let mut counted = observed.blocks_counted.lock();
        if counted.is_none() {
            *counted = Some(
                input
                    .fields
                    .raw(Field::RequestBody)?
                    .and_then(|body| body.get("messages"))
                    .and_then(|messages| Vec::<Message>::deserialize(messages).ok())
                    .map(|messages| count_blocks(&messages)),
            );
        }
        Ok(None)
    }

    fn attempt_ended(&self, input: &HookInput) -> HookOutput {
        let Some(observed) = input
            .call
            .as_ref()
            .and_then(|call| self.observed(&call.ids.call_id))
        else {
            return Ok(None);
        };
        let Some(logged) = input
            .fields
            .raw(Field::StandardLoggingPayload)?
            .and_then(|payload| LoggedAttempt::deserialize(payload).ok())
        else {
            return Ok(None);
        };
        let Some(observation) = logged.observe(&self.telemetry) else {
            return Ok(None);
        };
        if !observation.litellm_cache_hit {
            self.telemetry.record_attempt(&observation.attempt);
        }
        let succeeded = observation.succeeded;
        observed.attempts.lock().push(observation);
        if succeeded {
            observed.succeeded.send_replace(true);
        }
        Ok(None)
    }
}

struct Logging(Arc<GatewayTelemetry>);

impl Callback for Logging {
    type State = ();

    fn manifest(&self) -> &Manifest {
        &self.0.manifest
    }

    fn handle<'a>(&'a self, input: &'a HookInput, _: Option<&'a ()>) -> BoxFuture<'a, HookOutput> {
        Box::pin(async move {
            let heard = match input.hook {
                Hook::AttemptEnded => self.0.attempt_ended(input),
                Hook::PreCall => self.0.pre_call(input),
                _ => Ok(None),
            };
            if let Err(error) = heard {
                tracing::debug!(%error, "telemetry: a call went uncounted");
            }
            Ok(None)
        })
    }
}

/// The slice of `StandardLoggingPayload` telemetry reads.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct LoggedAttempt {
    status: Option<String>,
    custom_llm_provider: Option<String>,
    model_id: Option<String>,
    stream: Option<bool>,
    #[serde(rename = "startTime")]
    start_time: Option<f64>,
    #[serde(rename = "completionStartTime")]
    completion_start_time: Option<f64>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    cache_hit: Option<bool>,
    metadata: Option<LoggedMetadata>,
    error_information: Option<ErrorInformation>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct LoggedMetadata {
    usage_object: Option<UsageObject>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct UsageObject {
    prompt_tokens_details: Option<PromptTokensDetails>,
    cache_read_input_tokens: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct PromptTokensDetails {
    cached_tokens: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ErrorInformation {
    error_code: Option<String>,
    error_class: Option<String>,
}

impl ErrorInformation {
    fn status(&self) -> StatusClass {
        match self.error_class.as_deref() {
            Some("Timeout") => StatusClass::Timeout,
            Some("APIConnectionError") => StatusClass::ConnectionError,
            _ => StatusClass::from_status_code(
                self.error_code
                    .as_deref()
                    .and_then(|code| code.parse().ok()),
            ),
        }
    }
}

fn reported_provider(logged: Option<&str>) -> &str {
    match logged.filter(|provider| !provider.is_empty()) {
        None => "unknown",
        Some(provider) if provider.parse::<LlmProviders>().is_ok() => provider,
        Some(_) => OTHER_PROVIDER,
    }
}

impl LoggedAttempt {
    /// `None` for a failure before any deployment was picked, which made no provider call.
    fn observe(self, telemetry: &Telemetry) -> Option<Observation> {
        let succeeded = self.status.as_deref() == Some("success");
        let model_id = self.model_id.filter(|id| !id.is_empty());
        if !succeeded && model_id.is_none() {
            return None;
        }
        let stream = self.stream == Some(true);
        let provider_status = match succeeded {
            true => StatusClass::Success,
            false => self.error_information.unwrap_or_default().status(),
        };
        let latency_to_first_token_ms = match (
            succeeded && stream,
            self.start_time,
            self.completion_start_time,
        ) {
            (true, Some(start), Some(first)) => Some((first - start) * 1000.0),
            _ => None,
        };
        let usage = self.metadata.and_then(|metadata| metadata.usage_object);
        let cache_read = usage.map_or(0, |usage| {
            usage
                .prompt_tokens_details
                .and_then(|details| details.cached_tokens)
                .filter(|cached| *cached > 0)
                .or(usage.cache_read_input_tokens)
                .unwrap_or(0)
        });
        Some(Observation {
            attempt: AttemptRecord {
                provider: reported_provider(self.custom_llm_provider.as_deref()).to_owned(),
                provider_status,
                stream,
                deployment_hash: model_id.map(|id| telemetry.hash_deployment(&id)),
                latency_to_first_token_ms,
            },
            succeeded,
            tokens: match succeeded {
                true => TokenCounts {
                    input: self.prompt_tokens.unwrap_or(0),
                    output: self.completion_tokens.unwrap_or(0),
                    cache_read,
                },
                false => TokenCounts::default(),
            },
            litellm_cache_hit: succeeded && self.cache_hit == Some(true),
        })
    }
}

/// Times a request the proxy classifies as billable and records it once its body is sent, or
/// dropped by a client that went away.
pub(crate) async fn record(
    State(telemetry): State<Arc<GatewayTelemetry>>,
    CallId(call_id): CallId,
    method: Method,
    request: Request,
    next: Next,
) -> Response {
    let Some((_, endpoint)) = billable_route::classify(request.uri().path(), method.as_str())
    else {
        return next.run(request).await;
    };
    let header_keys = request
        .headers()
        .keys()
        .map(|name| name.as_str().to_owned())
        .collect();
    let observed = call_id.as_deref().map(|call_id| telemetry.begin(call_id));
    let started = Instant::now();
    let response = next.run(request).await;
    let stream = response
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| value.as_bytes().starts_with(b"text/event-stream"));
    let pending = Pending {
        telemetry,
        call_id,
        observed,
        record: RequestRecord {
            endpoint: endpoint.to_owned(),
            stream,
            litellm_status: StatusClass::from_status_code(Some(response.status().as_u16())),
            handled_by_rust: true,
            latency_to_headers_ms: Some(elapsed_ms(started)),
            header_keys,
            ..RequestRecord::default()
        },
        started,
    };
    let first_byte = Arc::new(std::sync::OnceLock::new());
    response.map(|body| {
        let first_byte_seen = first_byte.clone();
        let finished = Finished {
            pending: Some(pending),
            first_byte,
        };
        Body::new(http_body_util::BodyExt::map_frame(body, move |frame| {
            let _ = &finished;
            if frame.data_ref().is_some_and(|data| !data.is_empty()) {
                let _ = first_byte_seen.set(Instant::now());
            }
            frame
        }))
    })
}

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// A request whose response has started, waiting for its body to finish.
struct Pending {
    telemetry: Arc<GatewayTelemetry>,
    call_id: Option<String>,
    observed: Option<Arc<Observed>>,
    record: RequestRecord,
    started: Instant,
}

impl Pending {
    async fn finish(self, first_byte: Option<Instant>) {
        let Self {
            telemetry,
            call_id,
            observed,
            record,
            started,
        } = self;
        let (settled_by, provider_attempts, blocks) = match &observed {
            Some(observed) => {
                observed.settle(SETTLE_TIMEOUT).await;
                let (settled_by, provider_attempts) = observed.settled_by();
                (
                    settled_by,
                    provider_attempts,
                    observed.blocks_counted.lock().clone().flatten(),
                )
            }
            None => (None, 0, None),
        };
        if let Some(call_id) = &call_id {
            telemetry.end(call_id);
        }
        let latency_to_first_byte_ms =
            first_byte.map(|at| at.duration_since(started).as_secs_f64() * 1000.0);
        telemetry.telemetry.record_request(match settled_by {
            Some(settled_by) => RequestRecord {
                provider: Some(settled_by.attempt.provider),
                deployment_hash: settled_by.attempt.deployment_hash,
                provider_status: settled_by.attempt.provider_status,
                litellm_cache_hit: settled_by.litellm_cache_hit,
                provider_cache_hit: settled_by.tokens.cache_read > 0,
                provider_attempts,
                tokens: settled_by.tokens,
                latency_to_first_byte_ms,
                blocks,
                ..record
            },
            None => RequestRecord {
                latency_to_first_byte_ms,
                blocks,
                ..record
            },
        });
    }
}

/// Dropped with the response body, which is when the last byte was sent or the client left.
struct Finished {
    pending: Option<Pending>,
    first_byte: Arc<std::sync::OnceLock<Instant>>,
}

impl Drop for Finished {
    fn drop(&mut self) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let first_byte = self.first_byte.get().copied();
        litellm_call_scope::spawn_detached(pending.finish(first_byte));
    }
}

#[cfg(test)]
mod tests {
    use axum::{
        Router,
        body::to_bytes,
        http::{HeaderMap, StatusCode},
        routing::{get, post},
    };
    use litellm_callbacks::{CallFacts, CallIds, FieldValues};
    use litellm_telemetry::{Consent, ExportOutcome, Exporter, Report};
    use rstest::rstest;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;

    const ALL_GROUPS: &str = "heartbeat,request_success,token_info,request_taxonomy,event_details";

    #[derive(Default)]
    struct Capture(Mutex<Vec<Value>>);

    struct Captured(Arc<Capture>);

    impl Exporter for Captured {
        fn export<'a>(&'a self, report: &'a Report) -> BoxFuture<'a, ExportOutcome> {
            self.0
                .0
                .lock()
                .push(serde_json::from_slice(&report.to_json()).unwrap());
            Box::pin(async { ExportOutcome::Sent })
        }
    }

    fn gateway_telemetry(capture: &Arc<Capture>) -> Arc<GatewayTelemetry> {
        let telemetry = Telemetry::new(TelemetryParts {
            consent: Consent::parse(ALL_GROUPS).unwrap(),
            litellm_version: LITELLM_VERSION.to_owned(),
            exporter: Box::new(Captured(capture.clone())),
            hasher: DeploymentHasher::new(b"salt"),
            clock: system_clock,
            max_rows: DEFAULT_MAX_ROWS,
        })
        .unwrap();
        Arc::new(GatewayTelemetry::over(telemetry, Duration::from_secs(3600)))
    }

    fn hook_input(hook: Hook, call_id: &str, field: Field, value: Value) -> HookInput {
        HookInput {
            hook,
            fields: FieldValues::new(FieldSet::of(&[field])).with(field, value),
            call: Some(CallFacts {
                ids: CallIds {
                    call_id: call_id.to_owned(),
                    ..CallIds::default()
                },
                ..CallFacts::default()
            }),
        }
    }

    fn pre_call(call_id: &str) -> HookInput {
        let body =
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]});
        hook_input(Hook::PreCall, call_id, Field::RequestBody, body)
    }

    fn attempt_ended(call_id: &str, payload: Value) -> HookInput {
        hook_input(
            Hook::AttemptEnded,
            call_id,
            Field::StandardLoggingPayload,
            payload,
        )
    }

    /// A route that logs a failed attempt, then the one that served the call, as a retried call
    /// does before its response starts.
    fn app(telemetry: Arc<GatewayTelemetry>) -> Router {
        let logging = telemetry.to_registered_callback();
        let route = Router::new()
            .route(
                "/v1/messages",
                post(move |headers: HeaderMap| async move {
                    let call_id = headers["x-litellm-call-id"].to_str().unwrap().to_owned();
                    let failed = json!({
                        "status": "failure",
                        "custom_llm_provider": "anthropic",
                        "model_id": "deployment-1",
                        "error_information": {"error_code": "529", "error_class": "InternalServerError"},
                    });
                    let served = json!({
                        "status": "success",
                        "custom_llm_provider": "anthropic",
                        "model_id": "deployment-2",
                        "stream": false,
                        "startTime": 0.0,
                        "prompt_tokens": 12,
                        "completion_tokens": 3,
                        "metadata": {"usage_object": {"cache_read_input_tokens": 8}},
                    });
                    logging.handle(&pre_call(&call_id), None).await.unwrap();
                    for payload in [failed, served] {
                        logging.handle(&attempt_ended(&call_id, payload), None).await.unwrap();
                    }
                    (StatusCode::OK, "{}")
                }),
            )
            .route("/health/readiness", get(|| async { "ok" }));
        crate::middleware::inference(route, Some(telemetry))
    }

    async fn reported(telemetry: &GatewayTelemetry, capture: &Capture, rows: usize) -> Value {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                telemetry.telemetry.flush().await;
                let requests = capture
                    .0
                    .lock()
                    .iter()
                    .map(|report| report["requests"].as_array().unwrap().len())
                    .sum::<usize>();
                if requests >= rows {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let reports = capture.0.lock();
        json!({
            "requests": reports.iter().flat_map(|report| report["requests"].as_array().unwrap().clone()).collect::<Vec<_>>(),
            "attempts": reports.iter().flat_map(|report| report["attempts"].as_array().unwrap().clone()).collect::<Vec<_>>(),
        })
    }

    #[rstest]
    #[tokio::test]
    async fn a_served_request_is_recorded_with_the_attempt_that_settled_it() {
        let capture = Arc::new(Capture::default());
        let telemetry = gateway_telemetry(&capture);
        let response = app(telemetry.clone())
            .oneshot(
                Request::post("/v1/messages")
                    .header("anthropic-version", "2023-06-01")
                    .header("x-secret-header", "value")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let reported = reported(&telemetry, &capture, 1).await;
        let request = &reported["requests"][0];
        let hasher = DeploymentHasher::new(b"salt");
        let fields = [
            "endpoint",
            "litellm_status",
            "handled_by_rust",
            "provider",
            "deployment_hash",
            "provider_status",
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "provider_cache_hit",
            "provider_attempts",
            "header_keys",
            "block_types",
        ];
        let picked: serde_json::Map<String, Value> = fields
            .iter()
            .map(|field| ((*field).to_owned(), request[*field].clone()))
            .collect();
        assert_eq!(
            Value::Object(picked),
            json!({
                "endpoint": "/v1/messages",
                "litellm_status": "2xx",
                "handled_by_rust": true,
                "provider": "anthropic",
                "deployment_hash": hasher.hash("deployment-2"),
                "provider_status": "2xx",
                "input_tokens": 12,
                "output_tokens": 3,
                "cache_read_tokens": 8,
                "provider_cache_hit": true,
                "provider_attempts": {"counts": [0, 0, 1, 0, 0], "invalid": 0},
                "header_keys": {"anthropic-version": 1, "other": 1},
                "block_types": {"text": 1},
            })
        );
        assert_eq!(
            reported["attempts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|attempt| (
                    attempt["provider_status"].clone(),
                    attempt["deployment_hash"].clone()
                ))
                .collect::<Vec<_>>(),
            vec![
                (json!("5xx"), json!(hasher.hash("deployment-1"))),
                (json!("2xx"), json!(hasher.hash("deployment-2"))),
            ]
        );
        assert!(telemetry.in_flight.lock().is_empty());
    }

    #[rstest]
    #[tokio::test]
    async fn a_route_that_is_not_billable_is_not_recorded() {
        let capture = Arc::new(Capture::default());
        let telemetry = gateway_telemetry(&capture);
        let response = app(telemetry.clone())
            .oneshot(
                Request::get("/health/readiness")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        telemetry.telemetry.flush().await;
        assert_eq!(capture.0.lock()[0]["requests"], json!([]));
    }

    struct Unreachable;

    impl Exporter for Unreachable {
        fn export<'a>(&'a self, _: &'a Report) -> BoxFuture<'a, ExportOutcome> {
            Box::pin(std::future::pending())
        }
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn an_unreachable_collector_does_not_hold_up_shutdown() {
        let telemetry = Telemetry::new(TelemetryParts {
            consent: Consent::parse(ALL_GROUPS).unwrap(),
            litellm_version: LITELLM_VERSION.to_owned(),
            exporter: Box::new(Unreachable),
            hasher: DeploymentHasher::random(),
            clock: system_clock,
            max_rows: DEFAULT_MAX_ROWS,
        })
        .unwrap();
        let telemetry = GatewayTelemetry::over(telemetry, Duration::from_secs(3600));
        tokio::time::timeout(LAST_FLUSH_DEADLINE * 2, telemetry.close())
            .await
            .unwrap();
    }

    #[rstest]
    #[tokio::test]
    async fn a_call_telemetry_cannot_read_still_goes_through() {
        let telemetry = gateway_telemetry(&Arc::default());
        let logging = telemetry.to_registered_callback();
        let _observed = telemetry.begin("call-1");
        for hook in [Hook::PreCall, Hook::AttemptEnded] {
            let unreadable = hook_input(hook, "call-1", Field::Model, json!("m"));
            assert!(matches!(logging.handle(&unreadable, None).await, Ok(None)));
        }
    }

    #[rstest]
    #[case::known(Some("anthropic"), "anthropic")]
    #[case::named_by_the_operator(Some("acme-internal"), "other")]
    #[case::empty(Some(""), "unknown")]
    #[case::missing(None, "unknown")]
    fn only_litellms_own_provider_names_are_reported(
        #[case] logged: Option<&str>,
        #[case] expected: &str,
    ) {
        assert_eq!(reported_provider(logged), expected);
    }

    #[rstest]
    #[case::timeout(json!({"error_code": "408", "error_class": "Timeout"}), StatusClass::Timeout)]
    #[case::connection(json!({"error_code": "500", "error_class": "APIConnectionError"}), StatusClass::ConnectionError)]
    #[case::rate_limited(json!({"error_code": "429", "error_class": "RateLimitError"}), StatusClass::ClientError)]
    #[case::no_code(json!({}), StatusClass::None)]
    fn a_failed_attempt_is_classed_by_its_error(
        #[case] information: Value,
        #[case] expected: StatusClass,
    ) {
        let information: ErrorInformation = serde_json::from_value(information).unwrap();
        assert_eq!(information.status(), expected);
    }
}
