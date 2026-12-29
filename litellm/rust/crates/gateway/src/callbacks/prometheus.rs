//! The proxy's `prometheus` callback as a callback of the stage: each attempt that ends is
//! recorded into the metric families `PrometheusLogger` declares, by the logic in
//! `litellm-callbacks-prometheus`, and `/metrics` writes them as `prometheus_client` does.
//!
//! Each attempt is read as Python's logger reads it, off the call's `StandardLoggingPayload`,
//! which the gateway builds from the call's record for the hook, through the fields of
//! [`logged_fields`]. The logger snapshots its configured exclusions and stream label at boot.
//! Each config's stream flag decides the value. Every served call is recorded.
//! `/metrics` is mounted in both modes,
//! where `admit` leaves the scrape to Python in front of it, since Python merges every process's
//! files. Accepted differences: Python's registry also holds the client's
//! `process_*`, `python_*` and `platform` collectors, which a Rust process has no counterpart of;
//! the metrics the proxy records outside the success and failure logs and the proxy failure hook
//! (budgets, the dynamic limiter's shares, and the fallback counters the router's fallback events
//! feed) are not recorded yet; the count of responses a provider filtered is declared but not
//! recorded yet; and a scrape is always answered in the text format, as a scraper
//! that asks for OpenMetrics still reads it.

use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    body::Body,
    extract::{Request, State},
    http::Uri,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
    routing::get,
};
use futures_util::future::BoxFuture;
use litellm_callbacks::{
    Activation, Callback, CallbackError, Field, FieldSet, Hook, HookInput, HookOutput, Manifest,
    Selection, Subscription,
};
use litellm_callbacks_prometheus::{
    Attempt, AttemptFacts, Event, HostFacts, Level, LogLine, LogSink, Moment, Prometheus, READS,
    SeriesLimits, Store, SystemClock,
    exposition::{self, CONTENT_TYPE, Scrape, render},
    families::{Exclusions, FamiliesError, configured_store},
    labels::{LabelValues, Settings},
    multiproc::Files,
    ops::{self, DeploymentFailure, DeploymentState, OpFacts, ProxyFailure},
    services::Services,
    store::OVERFLOW_LABEL_VALUE,
};
use litellm_config::{Config, Environment, IsTrueFlag, LiteLlmSettings, LitellmRole};
use litellm_env::Lookup;
use litellm_gateway_auth::Auth;
use litellm_gateway_auth_core::{Allowlists, Caller, Credential, Model};
use litellm_python_compat::lenient::Lenient;
use litellm_python_compat::{json::loaded_str, truthy::json_truthy};
use litellm_router_core::{
    Router,
    registry::{DeploymentFilter, ResolveScope},
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{Registered, logged_fields};
use crate::{
    host::RustRows,
    middleware::{
        gzip::{gzip_bytes, is_gzip_accepted},
        redirect_slashes, request_allowlist,
    },
};

/// The name the config's `callbacks` lists the logger by.
pub const NAME: &str = "prometheus";

/// Whether the `_created` series are written, which `prometheus_client` reads at import.
const DISABLE_CREATED: &str = "PROMETHEUS_DISABLE_CREATED_SERIES";

/// Python writes the logger's errors through `verbose_logger`, at the level the logger chose.
struct Logged;

impl LogSink for Logged {
    fn log(&self, line: &LogLine) {
        let message = format_log_line(line);
        match line.level {
            Level::Debug => tracing::debug!(callback = NAME, "{message}"),
            Level::Error => tracing::error!(callback = NAME, "{message}"),
        }
    }
}

/// `format % args` for the `%s` placeholders the logger writes.
fn format_log_line(line: &LogLine) -> String {
    let mut args = line.args.iter();
    let mut parts = line.format.split("%s");
    let mut text = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        text.push_str(args.next().map_or("%s", String::as_str));
        text.push_str(part);
    }
    text
}

/// The metrics of every call the gateway serves, and how a scrape reads them. Built once for the
/// process, so a reload keeps every series, as Python's registry does.
pub struct Metrics {
    exclusions: Exclusions,
    logger: Prometheus,
    manifest: Manifest,
    is_created_written: bool,
}

fn exclusion_names(setting: &Option<Lenient<BTreeSet<String>>>) -> Option<&BTreeSet<String>> {
    static EMPTY: BTreeSet<String> = BTreeSet::new();
    setting.as_ref().map_or(Some(&EMPTY), Lenient::valid)
}

impl Metrics {
    /// Registers the families and labels selected by `config`. The environment controls
    /// whether a scrape writes the `_created` series. With `PROMETHEUS_MULTIPROC_DIR`, Python's
    /// `MultiProcessCollector` merges this process's samples with those from its workers.
    pub fn new(
        environment: &dyn Lookup,
        variables: &Environment,
        config: &Config,
    ) -> Result<Arc<Self>, FamiliesError> {
        let settings = &config.litellm_settings;
        let files = variables
            .prometheus_multiproc_dir
            .as_ref()
            .map(|directory| Files::new(directory, std::process::id()));
        let emit_stream_label = settings
            .prometheus_emit_stream_label
            .is_some_and(IsTrueFlag::is_on);
        let (store, exclusions) = configured_store(
            SeriesLimits::default(),
            Box::new(SystemClock::default()),
            files,
            emit_stream_label,
            exclusion_names(&settings.prometheus_exclude_metrics),
            exclusion_names(&settings.prometheus_exclude_labels),
        )?;
        Ok(Arc::new(Self::over(
            store,
            exposition::is_created_written(environment.get(DISABLE_CREATED).as_deref()),
            emit_stream_label,
            exclusions,
        )))
    }

    /// The families `prometheus_system` records Redis and Postgres calls in, registered beside
    /// the logger's.
    pub(crate) fn services(&self) -> Result<Services, FamiliesError> {
        Services::register(self.logger.store().clone())
    }

    /// A malformed exclusion, an unknown name, or a reload that requires different families.
    pub(crate) fn unserved_exclusion(&self, settings: &LiteLlmSettings) -> Option<&'static str> {
        [
            (
                "litellm_settings.prometheus_exclude_metrics",
                &settings.prometheus_exclude_metrics,
                &self.exclusions.metrics,
            ),
            (
                "litellm_settings.prometheus_exclude_labels",
                &settings.prometheus_exclude_labels,
                &self.exclusions.labels,
            ),
        ]
        .into_iter()
        .find_map(|(key, requested, registered)| {
            let matches = registered
                .as_ref()
                .is_some_and(|names| exclusion_names(requested) == Some(names));
            (!matches).then_some(key)
        })
    }

    fn over(
        store: Store,
        is_created_written: bool,
        emit_stream_label: bool,
        exclusions: Exclusions,
    ) -> Self {
        let reads: Vec<Field> = READS
            .into_iter()
            .chain([Field::StandardLoggingPayload])
            .collect();
        Self {
            exclusions,
            logger: Prometheus::new(Arc::new(store), Arc::new(Logged), false),
            manifest: Manifest {
                selection: Selection {
                    activation: Activation::Required,
                    ..Selection::with_name(NAME)
                },
                subscriptions: vec![
                    Subscription {
                        reads: FieldSet::of(&reads),
                        ..Subscription::on(Hook::AttemptEnded)
                    },
                    Subscription {
                        reads: FieldSet::of(&[
                            Field::StandardLoggingPayload,
                            Field::Error,
                            Field::Model,
                        ]),
                        ..Subscription::on(Hook::PostCallFailure)
                    },
                ]
                .into_iter()
                .chain(emit_stream_label.then(|| Subscription {
                    reads: FieldSet::of(&[Field::RequestBody]),
                    ..Subscription::on(Hook::PreCall)
                }))
                .collect(),
                has_request_state: emit_stream_label,
            },
            is_created_written,
        }
    }

    /// The logger as a callback of `config`, whose model names `router` recognizes.
    pub(crate) fn to_registered(self: &Arc<Self>, router: Router, config: &Config) -> Registered {
        let recording = Recording {
            metrics: self.clone(),
            configured: Configured {
                settings: settings(config),
                is_recognized: Box::new(move |name| is_recognized(&router, name)),
            },
        };
        Registered::from(Arc::new(recording) as Arc<dyn litellm_callbacks::ErasedCallback>)
    }

    /// Records the attempt `input` ends, read as the logger reads it: what the logging payload
    /// logs of it, and of the deployment and its group what the request's params hold. A failed
    /// call also counts against its deployment, as `set_llm_deployment_failure_metrics` counts it.
    fn attempt_ended(&self, input: &HookInput, configured: &Configured) -> HookOutput {
        let Some(payload) = input.fields.raw(Field::StandardLoggingPayload)?.cloned() else {
            return Ok(None);
        };
        let mut fields = input.fields.clone();
        logged_fields::derive(&payload, &mut fields);
        let logged = HookInput {
            hook: input.hook,
            fields,
            call: input.call.clone(),
        };
        let Some((outcome, mut facts)) =
            AttemptFacts::read(&logged, host_facts(&payload, &configured.settings))?
        else {
            return Ok(None);
        };
        facts.model = Value::from(routed_model(&payload));
        facts.is_cache_hit = cache_hit(&payload);
        let Some(event) = Event::of(outcome) else {
            return Ok(None);
        };
        self.logger
            .run(&Attempt { event, facts })
            .map_err(CallbackError::from)?;
        if event == Event::Failure {
            self.deployment_failed(&payload, configured)?;
        }
        Ok(None)
    }

    /// `set_llm_deployment_failure_metrics`: the deployment the call was routed to is marked as
    /// in a partial outage, and its failure and its request are counted. A call refused before
    /// it was routed is counted with the deployment's labels empty.
    fn deployment_failed(
        &self,
        payload: &Value,
        configured: &Configured,
    ) -> Result<(), CallbackError> {
        let is_recognized = &configured.is_recognized;
        let metadata = &payload["metadata"];
        let information = &payload["error_information"];
        let model = routed_model(payload);
        let model_group = &payload["model_group"];
        let model_id = &payload["model_id"];
        let is_selected = json_truthy(model_id);
        let provider = or_empty(&payload["custom_llm_provider"]);
        let mut values = Map::from_iter([
            (
                "exception_status".to_owned(),
                information["error_code"].clone(),
            ),
            ("exception_class".to_owned(), exception_class(information)),
            (
                "hashed_api_key".to_owned(),
                metadata["user_api_key_hash"].clone(),
            ),
            (
                "api_key_alias".to_owned(),
                metadata["user_api_key_alias"].clone(),
            ),
            (
                "user_email".to_owned(),
                metadata["user_api_key_user_email"].clone(),
            ),
            ("team".to_owned(), metadata["user_api_key_team_id"].clone()),
            (
                "team_alias".to_owned(),
                metadata["user_api_key_team_alias"].clone(),
            ),
            ("tags".to_owned(), payload["request_tags"].clone()),
            (
                "client_ip".to_owned(),
                metadata["requester_ip_address"].clone(),
            ),
            ("user_agent".to_owned(), metadata["user_agent"].clone()),
        ]);
        let deployment = match is_selected {
            true => [
                Value::from(model),
                model_id.clone(),
                payload["api_base"].clone(),
                provider.clone(),
                if json_truthy(model_group) {
                    model_group.clone()
                } else {
                    Value::from(model)
                },
                model_group.clone(),
            ],
            false => {
                let requested = match model {
                    "" => model_group,
                    model => &Value::from(model),
                };
                [
                    Value::from(""),
                    Value::from(""),
                    Value::from(""),
                    Value::from(""),
                    or_empty(&bounded_requested_model_label(requested, is_recognized)),
                    bounded_requested_model_label(model_group, is_recognized),
                ]
            }
        };
        let names = [
            "litellm_model_name",
            "model_id",
            "api_base",
            "api_provider",
            "requested_model",
            "model_group",
        ];
        values.extend(names.into_iter().map(str::to_owned).zip(deployment));
        if is_selected {
            self.record(
                &configured.settings,
                &OpFacts::DeploymentState(DeploymentState {
                    litellm_model_name: Value::from(model),
                    model_id: model_id.clone(),
                    api_base: payload["api_base"].clone(),
                    api_provider: provider,
                    state: Value::from(1),
                }),
            )?;
        }
        self.record(
            &configured.settings,
            &OpFacts::DeploymentFailure(DeploymentFailure {
                values: LabelValues::from_enum(&values),
                has_exception: true,
            }),
        )
    }

    /// `async_post_call_failure_hook`: the call the proxy answered with an error is counted as
    /// failed and as a request, labelled with the status it was answered with and the client's
    /// address and user agent the proxy stamped on the request's metadata. With
    /// `prometheus_emit_stream_label` on it is also labelled with the `stream` the request sent,
    /// as `str(request_data.get("stream"))` reads it: what the pre-call hook saw in the body, or
    /// for a call refused before that hook, what the payload's `model_parameters` keep of it.
    fn post_call_failure(
        &self,
        input: &HookInput,
        configured: &Configured,
        sent: Option<&SentStream>,
    ) -> HookOutput {
        let Some(payload) = input.fields.raw(Field::StandardLoggingPayload)? else {
            return Ok(None);
        };
        let metadata = &payload["metadata"];
        let information = &payload["error_information"];
        let status = input
            .fields
            .raw(Field::Error)?
            .map(|error| error["status_code"].clone())
            .filter(|status| !status.is_null())
            .map_or_else(
                || information["error_code"].clone(),
                |status| Value::from(status.to_string()),
            );
        let status = match status {
            Value::String(status) => status,
            _ => "None".to_owned(),
        };
        let requested = input
            .fields
            .raw(Field::Model)?
            .cloned()
            .unwrap_or_else(|| Value::from(""));
        let service_tier = litellm_gateway_inference::record::try_read(|entries| {
            entries.service_tier().and_then(|tier| {
                super::logged_fields::normalize_requested_service_tier(&Value::from(tier))
            })
        })
        .flatten()
        .or_else(|| super::logged_fields::requested_service_tier(payload));
        let values = json!({
            "end_user": metadata["user_api_key_end_user_id"],
            "user": metadata["user_api_key_user_id"],
            "user_email": metadata["user_api_key_user_email"],
            "hashed_api_key": if status == "401" { &Value::Null } else { &metadata["user_api_key_hash"] },
            "api_key_alias": metadata["user_api_key_alias"],
            "team": metadata["user_api_key_team_id"],
            "team_alias": metadata["user_api_key_team_alias"],
            "org_id": metadata["user_api_key_org_id"],
            "org_alias": metadata["user_api_key_org_alias"],
            "requested_model": bounded_requested_model_label(&requested, &configured.is_recognized),
            "status_code": status,
            "exception_status": status,
            "exception_class": exception_class(information),
            "rate_limit_category": information["error_rate_limit_category"],
            "rate_limit_type": information["error_rate_limit_type"],
            "tags": payload["request_tags"],
            "route": metadata["user_api_key_request_route"],
            "client_ip": metadata["requester_ip_address"],
            "user_agent": metadata["user_agent"],
            "model_id": payload["model_id"],
            "api_provider": payload["custom_llm_provider"],
            "service_tier": service_tier,
            "stream": match configured.settings.emit_stream_label {
                true => Value::from(
                    sent.and_then(|sent| sent.0.get().cloned())
                        .unwrap_or_else(|| loaded_str(&payload["model_parameters"]["stream"])),
                ),
                false => Value::Null,
            },
        });
        let values = LabelValues::deserialize(values)
            .map_err(|error| CallbackError::Failed(format!("prometheus proxy_failure: {error}")))?;
        self.record(
            &configured.settings,
            &OpFacts::ProxyFailure(ProxyFailure { values }),
        )?;
        Ok(None)
    }

    fn record(&self, settings: &Settings, op: &OpFacts) -> Result<(), CallbackError> {
        ops::record(self.logger.store(), settings, op).map_err(|error| {
            let name: &'static str = op.name().into();
            CallbackError::Failed(format!("prometheus {name}: {}", error.message))
        })
    }

    /// What a scrape asking for `names` is answered with.
    pub fn scrape(&self, names: Vec<String>) -> String {
        render(
            self.logger.store(),
            &Scrape {
                names,
                is_created_written: self.is_created_written,
            },
        )
    }
}

/// The payload's `cache_hit` as `_increment_cache_metrics` reads it: `None` asks nothing of the
/// cache, `True` is a hit and anything else a miss.
fn cache_hit(payload: &Value) -> Option<bool> {
    match &payload["cache_hit"] {
        Value::Null => None,
        Value::Bool(true) => Some(true),
        _ => Some(false),
    }
}

/// `kwargs["model"]` once routed: the deployment's model without its provider, else the model the
/// payload logs.
fn routed_model(payload: &Value) -> &str {
    let logged = payload["model"].as_str().unwrap_or_default();
    payload["hidden_params"]["litellm_model_name"]
        .as_str()
        .map_or(logged, |model| {
            model.split_once('/').map_or(model, |(_, model)| model)
        })
}

/// Whether the proxy's router recognizes `name`, which a client-supplied model has to be for
/// the logger to label a series with it.
type Recognized = Box<dyn Fn(&str) -> bool + Send + Sync>;

/// `_bounded_requested_model_label`: a model the router recognizes, by a model group, an alias,
/// a routing group, a deployment id or a wildcard route, or a team's public name for a model, is
/// kept, and any other the client named is counted as `other`.
fn bounded_requested_model_label(requested: &Value, is_recognized: &Recognized) -> Value {
    match requested {
        Value::Null => Value::Null,
        Value::String(name) if name.is_empty() || is_recognized(name) => requested.clone(),
        _ => Value::from(OVERFLOW_LABEL_VALUE),
    }
}

/// `_core_is_recognized_model`, and the team public names `_bounded_requested_model_label` also
/// keeps.
fn is_recognized(router: &Router, name: &str) -> bool {
    let registry = router.registry();
    registry.resolve(name, ResolveScope::default()).is_some()
        || registry
            .deployments(&DeploymentFilter::default())
            .iter()
            .any(|deployment| deployment.model_info.team_public_model_name.as_deref() == Some(name))
}

/// `_get_exception_class_name` of the exception the payload logs: the class, after its
/// provider's name capitalized. The proxy's own limiters' 429 keeps the `HTTPException` it was
/// labelled before, and a budget refusal names no provider.
fn exception_class(information: &Value) -> Value {
    let class = information["error_class"].as_str().unwrap_or_default();
    match class {
        "ProxyRateLimitError" => return Value::from("HTTPException"),
        "BudgetExceededError" => return Value::from(class),
        _ => {}
    }
    let provider = information["llm_provider"].as_str().unwrap_or_default();
    let mut letters = provider.chars();
    let prefix = letters.next().map_or_else(String::new, |first| {
        format!("{}{}.", first.to_uppercase(), letters.as_str())
    });
    Value::from(format!("{prefix}{class}"))
}

/// `value or ""`.
fn or_empty(value: &Value) -> Value {
    match json_truthy(value) {
        true => value.clone(),
        false => Value::from(""),
    }
}

/// The logger's `settings`, the deployment labels the logging payload carries, and the logger's
/// clock, which stands in for an end time the call did not log.
fn host_facts(payload: &Value, settings: &Settings) -> HostFacts {
    let deployment_labels = ["model_group", "model_id", "api_base", "custom_llm_provider"]
        .into_iter()
        .map(|name| {
            (
                name.to_owned(),
                payload.get(name).cloned().unwrap_or(Value::Null),
            )
        })
        .collect();
    HostFacts {
        settings: settings.clone(),
        deployment_labels,
        now: Some(now()),
    }
}

fn now() -> Moment {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    Moment {
        us: i64::try_from(elapsed.as_micros()).unwrap_or(i64::MAX),
        is_aware: false,
    }
}

/// The logger's settings `config` sets: `prometheus_emit_stream_label`, which `admit` refuses where
/// it reads on here and off in the proxy.
fn settings(config: &Config) -> Settings {
    Settings {
        emit_stream_label: config
            .litellm_settings
            .prometheus_emit_stream_label
            .is_some_and(IsTrueFlag::is_on),
        ..Settings::default()
    }
}

/// The `stream` one request's body sent, as `str()` writes it, once its pre-call hook ran.
#[derive(Default)]
struct SentStream(OnceLock<String>);

/// What one config decides of how the logger labels a call: its settings, and whether its router
/// recognizes a model the client named, which is then labelled with its own name.
struct Configured {
    settings: Settings,
    is_recognized: Recognized,
}

/// The logger as one config's callback: the process's metrics, and what the config decides.
struct Recording {
    metrics: Arc<Metrics>,
    configured: Configured,
}

impl Callback for Recording {
    type State = SentStream;

    fn manifest(&self) -> &Manifest {
        &self.metrics.manifest
    }

    fn request_state(&self) -> Option<SentStream> {
        self.configured
            .settings
            .emit_stream_label
            .then(SentStream::default)
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        state: Option<&'a SentStream>,
    ) -> BoxFuture<'a, HookOutput> {
        Box::pin(async move {
            match input.hook {
                Hook::PreCall => pre_call(input, state),
                Hook::AttemptEnded => self.metrics.attempt_ended(input, &self.configured),
                Hook::PostCallFailure => {
                    self.metrics
                        .post_call_failure(input, &self.configured, state)
                }
                _ => Ok(None),
            }
        })
    }
}

fn pre_call(input: &HookInput, sent: Option<&SentStream>) -> HookOutput {
    let (Some(sent), Some(body)) = (sent, input.fields.raw(Field::RequestBody)?) else {
        return Ok(None);
    };
    let _ = sent.0.set(loaded_str(&body["stream"]));
    Ok(None)
}

/// `/metrics` as the proxy mounts it, behind `PrometheusAuthMiddleware`, which authenticates every
/// scrape unless `require_auth_for_metrics_endpoint` is `false`. The app is mounted at
/// `/metrics/`, so Starlette redirects `/metrics` there. Mounted in both modes when the config
/// registers the logger, and `admit` decides whether this app answers a scrape.
pub(crate) fn router(metrics: Arc<Metrics>, auth: Auth<RustRows>, config: &Config) -> axum::Router {
    let router = axum::Router::new()
        .route("/metrics", get(redirect_slashes::with_slash))
        .route("/metrics/", get(scrape))
        .with_state(metrics);
    if is_open(config) {
        return router;
    }
    let scrape_auth = ScrapeAuth {
        auth,
        allowlists: Arc::new(Allowlists::new(&config.general_settings)),
    };
    router.route_layer(axum::middleware::from_fn_with_state(
        scrape_auth,
        authorize_scrape,
    ))
}

/// `litellm.require_auth_for_metrics_endpoint is False`: only the boolean `false` opens it.
pub(crate) fn is_open(config: &Config) -> bool {
    matches!(
        config.litellm_settings.require_auth_for_metrics_endpoint,
        Some(litellm_config::Value::Bool(false))
    )
}

/// What `PrometheusAuthMiddleware`'s call to `user_api_key_auth` checks a scrape with: the
/// proxy's address and route allowlists, which `pre_db_read_auth_checks` checks first, and the
/// caller's credential.
#[derive(Clone)]
struct ScrapeAuth {
    auth: Auth<RustRows>,
    allowlists: Arc<Allowlists>,
}

fn lists_routes(caller: &Caller<RustRows>) -> bool {
    match &caller.credential {
        Credential::Key { key, .. } => !key.reaches_every_route(),
        Credential::MasterKey | Credential::DatabaseUnavailable | Credential::Jwt { .. } => false,
    }
}

/// The proxy answers a scrape its auth refuses 401 with why, as a JSON string. An address or a
/// route `general_settings.allowed_ips` or `allowed_routes` leaves out is refused before the
/// credential is read, as `pre_db_read_auth_checks` refuses it, on the path without its root
/// path. A key that is no proxy admin is refused, as the proxy's route checks refuse it a route
/// that is no LLM route, and so is a key with `allowed_routes`, whose groups the gateway reads for
/// the routes it serves alone.
async fn authorize_scrape(
    State(ScrapeAuth { auth, allowlists }): State<ScrapeAuth>,
    request: Request,
    next: Next,
) -> Response {
    let (parts, body) = request.into_parts();
    let listed = request_allowlist::check_allowlists(
        &allowlists,
        parts.uri.path(),
        &parts.headers,
        &parts.extensions,
    );
    let why = match listed {
        Err(denial) => denial.to_string(),
        Ok(()) => match auth.authenticate_parts(&parts, Model::Named(None)).await {
            Ok(caller) if lists_routes(&caller) => {
                "a key with allowed_routes cannot read the metrics".to_owned()
            }
            Ok(caller) if caller.role() == LitellmRole::ProxyAdmin => {
                return next.run(Request::from_parts(parts, body)).await;
            }
            Ok(_) => "only a proxy admin can read the metrics".to_owned(),
            Err(error) => error.to_string(),
        },
    };
    let message = format!(
        "Unauthorized access to metrics endpoint: {why} To allow unauthenticated access, set `litellm_settings.require_auth_for_metrics_endpoint: false` in your proxy_config.yaml."
    );
    (
        StatusCode::UNAUTHORIZED,
        [(header::CONTENT_TYPE, "application/json")],
        Value::String(message).to_string(),
    )
        .into_response()
}

/// `make_metrics_asgi_app`: `name[]` restricts the scrape, it is written off the request path,
/// and a client that accepts gzip gets it gzipped.
async fn scrape(State(metrics): State<Arc<Metrics>>, uri: Uri, headers: HeaderMap) -> Response {
    let names = url::form_urlencoded::parse(uri.query().unwrap_or_default().as_bytes())
        .filter(|(key, _)| key == "name[]")
        .map(|(_, value)| value.into_owned())
        .collect();
    let is_gzip = is_gzip_accepted(&headers);
    let written = tokio::task::spawn_blocking(move || {
        let text = metrics.scrape(names).into_bytes();
        if is_gzip { gzip_bytes(&text) } else { Ok(text) }
    })
    .await;
    let Ok(Ok(body)) = written else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let mut response = Response::new(Body::from(body));
    let response_headers = response.headers_mut();
    response_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(CONTENT_TYPE));
    if is_gzip {
        response_headers.insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
    }
    response
}

#[cfg(test)]
mod tests {
    use litellm_callbacks::{CallFacts, FieldValues};
    use litellm_callbacks_prometheus::{ManualClock, families::default_store};
    use litellm_gateway_auth_core::{Affiliation, Via};
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::host::auth::Key;

    fn acting_as(key: Key) -> Caller<RustRows> {
        Caller {
            credential: Credential::Key {
                key,
                via: Via::OwnToken,
            },
            affiliation: Affiliation::nobody(),
            end_user: None,
        }
    }

    #[rstest]
    #[case::a_key_without_a_list(acting_as(Key::from_hash("hash", None)), false)]
    #[case::a_key_with_one(
        acting_as(Key::from_hash("hash", None).with_allowed_routes(&["/v1/messages"])),
        true
    )]
    #[case::a_key_listing_the_scrape_itself(
        acting_as(Key::from_hash("hash", None).with_allowed_routes(&["/metrics"])),
        true
    )]
    #[case::the_master_key(Caller::master_key(None), false)]
    fn only_a_key_with_a_route_list_is_kept_from_a_scrape_by_it(
        #[case] caller: Caller<RustRows>,
        #[case] kept: bool,
    ) {
        assert_eq!(lists_routes(&caller), kept);
    }

    fn every_model() -> Configured {
        Configured {
            settings: Settings::default(),
            is_recognized: Box::new(|_| true),
        }
    }

    fn metrics() -> Metrics {
        stream_metrics(false)
    }

    fn stream_metrics(emit_stream_label: bool) -> Metrics {
        let store = default_store(
            SeriesLimits::default(),
            Box::new(ManualClock::default()),
            None,
            emit_stream_label,
        )
        .unwrap_or_else(|error| panic!("{error}"));
        Metrics::over(store, false, emit_stream_label, Exclusions::default())
    }

    /// The payload document of a call the master key made, as the gateway builds it.
    fn payload(status: &str) -> Value {
        json!({
            "model": "claude-haiku-5-5",
            "model_group": "claude",
            "model_id": "deployment-1",
            "api_base": "https://api.anthropic.com/v1/messages",
            "custom_llm_provider": "anthropic",
            "status": status,
            "stream": false,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "response_cost": 0.000_25,
            "request_tags": [],
            "response": {},
            "model_parameters": {},
            "metadata": {
                "user_api_key_hash": "litellm_proxy_master_key",
                "user_api_key_user_id": "default_user_id",
                "user_api_key_alias": null,
                "user_api_key_spend": null,
                "user_api_key_max_budget": null,
                "user_api_key_budget_reset_at": null,
                "user_api_key_user_email": null,
                "user_api_key_user_spend": null,
                "user_api_key_user_max_budget": null,
                "user_api_key_team_id": null,
                "user_api_key_team_alias": null,
                "user_api_key_team_spend": null,
                "user_api_key_team_max_budget": null,
                "user_api_key_org_id": null,
                "user_api_key_org_alias": null,
                "user_api_key_project_id": null,
                "user_api_key_project_alias": null,
                "user_api_key_end_user_id": null,
                "user_api_key_request_route": null,
                "requester_ip_address": "127.0.0.1",
                "user_agent": "curl/8",
            },
            "hidden_params": {"additional_headers": {}},
        })
    }

    fn ended(outcome: &str, values: Vec<(Field, Value)>) -> HookInput {
        let mut fields = FieldValues::new(metrics().manifest.subscriptions[0].reads);
        let status = if outcome == "success" {
            "success"
        } else {
            "failure"
        };
        for (field, value) in [
            vec![
                (Field::Outcome, json!(outcome)),
                (Field::StandardLoggingPayload, payload(status)),
                (Field::LoggedKeyIdentity, json!({"request_user": null})),
            ],
            values,
        ]
        .concat()
        {
            fields.insert(field, value);
        }
        HookInput {
            hook: Hook::AttemptEnded,
            fields,
            call: Some(CallFacts::default()),
        }
    }

    /// `ms` past a fixed second, naive as the logging payload's times are.
    fn moment(ms: u32) -> Value {
        json!({"year": 2026, "month": 11, "day": 23, "hour": 5, "minute": 0, "second": 0, "microsecond": ms * 1000})
    }

    fn sample<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
        text.lines()
            .filter(|line| line.starts_with(&format!("{name}{{")))
            .collect()
    }

    /// A served call's hook input, as the success log hands it over.
    fn served() -> HookInput {
        ended(
            "success",
            vec![
                (Field::Usage, json!({"response": {"prompt_tokens": 20}})),
                (Field::LoggedModelGroup, json!({"value": "claude"})),
                (
                    Field::Deployment,
                    json!({"model_info": {"id": "deployment-1"}, "provider": "anthropic"}),
                ),
                (
                    Field::AttemptTiming,
                    json!({
                        "start": moment(0),
                        "api_call_start": moment(100),
                        "end": moment(600),
                        "logged_start": moment(0),
                        "logged_end": moment(600),
                    }),
                ),
            ],
        )
    }

    #[rstest]
    fn a_served_call_is_labelled_as_its_logging_payload_logs_it() {
        let metrics = metrics();
        let input = served();
        let ended = metrics.attempt_ended(&input, &every_model());
        assert!(matches!(ended, Ok(None)), "{ended:?}");
        let text = metrics.scrape(Vec::new());
        let deployment = sample(&text, "litellm_deployment_success_responses_total");
        assert_eq!(deployment.len(), 1, "{text}");
        for label in [
            "api_base=\"https://api.anthropic.com/v1/messages\"",
            "litellm_model_name=\"claude-haiku-5-5\"",
            "client_ip=\"127.0.0.1\"",
            "user_agent=\"curl/8\"",
        ] {
            assert!(deployment[0].contains(label), "{label} in {text}");
        }
        let spend = sample(&text, "litellm_spend_metric_total");
        assert!(spend[0].ends_with(" 0.00025"), "{text}");
        let tokens = sample(&text, "litellm_total_tokens_metric_total");
        assert!(tokens[0].ends_with(" 30.0"), "{text}");
    }

    #[rstest]
    #[case::a_miss(json!(false), 0, 1)]
    #[case::a_hit(json!(true), 1, 0)]
    #[case::the_cache_not_asked(Value::Null, 0, 0)]
    fn a_served_call_is_counted_by_the_cache_hit_its_logging_payload_logs(
        #[case] cache_hit: Value,
        #[case] hits: usize,
        #[case] misses: usize,
    ) {
        let metrics = metrics();
        let mut input = served();
        let mut payload = payload("success");
        payload["cache_hit"] = cache_hit;
        input.fields.insert(Field::StandardLoggingPayload, payload);
        let ended = metrics.attempt_ended(&input, &every_model());
        assert!(matches!(ended, Ok(None)), "{ended:?}");
        let text = metrics.scrape(Vec::new());
        assert_eq!(
            (
                sample(&text, "litellm_cache_hits_metric_total").len(),
                sample(&text, "litellm_cache_misses_metric_total").len(),
            ),
            (hits, misses),
            "{text}"
        );
    }

    #[rstest]
    fn a_failed_call_counts_a_failure() {
        let metrics = metrics();
        let _ = metrics.attempt_ended(&ended("failure", Vec::new()), &every_model());
        let text = metrics.scrape(Vec::new());
        assert_eq!(
            sample(&text, "litellm_llm_api_failed_requests_metric_total").len(),
            1,
            "{text}"
        );
        assert!(sample(&text, "litellm_requests_metric_total").is_empty());
    }

    fn failed_payload(model_id: Value) -> Value {
        let mut payload = payload("failure");
        payload["model_id"] = model_id;
        payload["error_information"] = json!({
            "error_code": "500",
            "error_class": "InternalServerError",
            "llm_provider": "anthropic",
            "error_rate_limit_category": null,
            "error_rate_limit_type": null,
        });
        payload["metadata"]["user_api_key_request_route"] = json!("/v1/messages");
        payload
    }

    #[rstest]
    fn a_failed_call_counts_against_the_deployment_it_was_routed_to() {
        let metrics = metrics();
        let mut input = ended("failure", Vec::new());
        input.fields.insert(
            Field::StandardLoggingPayload,
            failed_payload(json!("deployment-1")),
        );
        let _ = metrics.attempt_ended(&input, &every_model());
        let text = metrics.scrape(Vec::new());
        let failures = sample(&text, "litellm_deployment_failure_responses_total");
        assert_eq!(failures.len(), 1, "{text}");
        for label in [
            "exception_class=\"Anthropic.InternalServerError\"",
            "exception_status=\"500\"",
            "litellm_model_name=\"claude-haiku-5-5\"",
            "model_group=\"claude\"",
            "requested_model=\"claude\"",
            "model_id=\"deployment-1\"",
        ] {
            assert!(failures[0].contains(label), "{label} in {text}");
        }
        assert_eq!(
            sample(&text, "litellm_deployment_total_requests_total").len(),
            1,
            "{text}"
        );
        let state = sample(&text, "litellm_deployment_state");
        assert!(state[0].ends_with(" 1.0"), "{text}");
    }

    #[rstest]
    #[case::recognized(true, "requested_model=\"claude\"")]
    #[case::unrecognized(false, "requested_model=\"other\"")]
    fn a_call_refused_before_routing_is_counted_with_no_deployment(
        #[case] known: bool,
        #[case] requested: &str,
    ) {
        let metrics = metrics();
        let mut payload = failed_payload(Value::Null);
        payload["model"] = json!("claude");
        let mut input = ended("failure", Vec::new());
        input.fields.insert(Field::StandardLoggingPayload, payload);
        let configured = Configured {
            settings: Settings::default(),
            is_recognized: Box::new(move |_| known),
        };
        let _ = metrics.attempt_ended(&input, &configured);
        let text = metrics.scrape(Vec::new());
        let failures = sample(&text, "litellm_deployment_failure_responses_total");
        assert!(failures[0].contains(requested), "{text}");
        assert!(failures[0].contains("model_id=\"\""), "{text}");
        assert!(
            sample(&text, "litellm_deployment_state").is_empty(),
            "{text}"
        );
    }

    #[rstest]
    #[case::answered(json!({"status_code": 529}), "529", "litellm_proxy_master_key")]
    #[case::refused_its_key(json!({"status_code": 401}), "401", "None")]
    #[case::never_answered(Value::Null, "500", "litellm_proxy_master_key")]
    fn a_failed_call_counts_as_the_proxy_answered_it(
        #[case] error: Value,
        #[case] status: &str,
        #[case] key: &str,
    ) {
        let metrics = metrics();
        let mut fields = FieldValues::new(metrics.manifest.subscriptions[1].reads);
        fields.insert(
            Field::StandardLoggingPayload,
            failed_payload(json!("deployment-1")),
        );
        fields.insert(Field::Model, json!("claude"));
        if !error.is_null() {
            fields.insert(Field::Error, error);
        }
        let input = HookInput {
            hook: Hook::PostCallFailure,
            fields,
            call: Some(CallFacts::default()),
        };
        let ran = metrics.post_call_failure(&input, &every_model(), None);
        assert!(matches!(ran, Ok(None)), "{ran:?}");
        let text = metrics.scrape(Vec::new());
        let failed = sample(&text, "litellm_proxy_failed_requests_metric_total");
        assert_eq!(failed.len(), 1, "{text}");
        for label in [
            format!("exception_status=\"{status}\""),
            format!("hashed_api_key=\"{key}\""),
            "route=\"/v1/messages\"".to_owned(),
            "client_ip=\"127.0.0.1\"".to_owned(),
            "user_agent=\"curl/8\"".to_owned(),
            "requested_model=\"claude\"".to_owned(),
            "exception_class=\"Anthropic.InternalServerError\"".to_owned(),
        ] {
            assert!(failed[0].contains(&label), "{label} in {text}");
        }
        let total = sample(&text, "litellm_proxy_total_requests_metric_total");
        assert!(
            total[0].contains(&format!("status_code=\"{status}\"")),
            "{text}"
        );
    }

    #[rstest]
    #[case::known_tier(json!({"service_tier": "flex"}), "flex")]
    #[case::uppercase_tier(json!({"service_tier": "Priority"}), "priority")]
    #[case::unknown_tier(json!({"service_tier": "attacker-controlled"}), "None")]
    #[case::missing_tier(json!({}), "None")]
    fn a_proxy_failure_labels_bounded_service_tier(
        #[case] model_parameters: Value,
        #[case] expected_tier: &str,
    ) {
        let metrics = metrics();
        let mut fields = FieldValues::new(metrics.manifest.subscriptions[1].reads);
        let mut payload = failed_payload(json!("deployment-1"));
        payload["model_parameters"] = model_parameters;
        fields.insert(Field::StandardLoggingPayload, payload);
        fields.insert(Field::Model, json!("claude"));
        let input = HookInput {
            hook: Hook::PostCallFailure,
            fields,
            call: Some(CallFacts::default()),
        };
        let ran = metrics.post_call_failure(&input, &every_model(), None);
        assert!(matches!(ran, Ok(None)), "{ran:?}");
        let text = metrics.scrape(Vec::new());
        let failed = sample(&text, "litellm_proxy_failed_requests_metric_total");
        assert_eq!(failed.len(), 1, "{text}");
        let expected_label = format!("service_tier=\"{expected_tier}\"");
        assert!(
            failed[0].contains(&expected_label),
            "{expected_label} in {text}"
        );
    }

    #[rstest]
    #[case::provider_raised(json!({"error_class": "RateLimitError", "llm_provider": "openai"}), "Openai.RateLimitError")]
    #[case::no_provider(json!({"error_class": "BadRequestError", "llm_provider": ""}), "BadRequestError")]
    #[case::proxy_limiter(json!({"error_class": "ProxyRateLimitError", "llm_provider": "litellm_proxy"}), "HTTPException")]
    #[case::budget(json!({"error_class": "BudgetExceededError", "llm_provider": "openai"}), "BudgetExceededError")]
    fn an_exception_is_named_as_the_logger_names_it(
        #[case] information: Value,
        #[case] expected: &str,
    ) {
        assert_eq!(exception_class(&information), json!(expected));
    }

    #[rstest]
    fn a_hook_without_a_payload_records_nothing() {
        let metrics = metrics();
        let mut input = ended("success", Vec::new());
        input.fields = FieldValues::new(metrics.manifest.subscriptions[0].reads);
        assert!(matches!(
            metrics.attempt_ended(&input, &every_model()),
            Ok(None)
        ));
        assert!(sample(&metrics.scrape(Vec::new()), "litellm_requests_metric_total").is_empty());
    }

    #[rstest]
    #[case::one_placeholder("a %s b", vec!["x"], "a x b")]
    #[case::missing_argument("%s and %s", vec!["x"], "x and %s")]
    fn a_log_line_is_formatted_as_python_formats_it(
        #[case] format: &'static str,
        #[case] args: Vec<&str>,
        #[case] expected: &str,
    ) {
        let line = LogLine::new(
            Level::Error,
            format,
            args.into_iter().map(str::to_owned).collect(),
        );
        assert_eq!(format_log_line(&line), expected);
    }
}
