//! The proxy's `prometheus` callback as a callback of the stage: each attempt that ends is
//! recorded into the metric families `PrometheusLogger` declares, by the logic in
//! `litellm-callbacks-prometheus`, and `/metrics` writes them as `prometheus_client` does.
//!
//! Each attempt is read as Python's logger reads it, off the call's `StandardLoggingPayload`,
//! which the gateway builds from the call's record for the hook, through the crate's `logged`
//! fields. The logger runs with its default settings, since `admit` leaves a config that sets any
//! Prometheus setting to Python. Every call the gateway serves is recorded, and `/metrics` is
//! mounted in both modes, where `admit` leaves the scrape to Python in front of it, since Python
//! merges every process's files. Accepted differences: Python's registry also holds the client's
//! `process_*`, `python_*` and `platform` collectors, which a Rust process has no counterpart of;
//! the metrics the proxy records outside the success and failure logs and the proxy failure hook
//! (budgets, the dynamic limiter's shares, and the fallback counters the router's fallback events
//! feed) are not recorded yet; and a scrape is always answered in the text format, as a scraper
//! that asks for OpenMetrics still reads it.

use std::sync::Arc;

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
    Activation, Callback, Hook, HookInput, HookOutput, Manifest, Selection, Subscription,
};
use litellm_callbacks_prometheus::{
    Level, LogLine, LogSink, Prometheus, Recognized, SeriesLimits, Store, SystemClock,
    attempt_reads,
    exposition::{self, CONTENT_TYPE, Scrape, render},
    failure_reads,
    families::{FamiliesError, default_store},
    labels::Settings,
    multiproc::Files,
};
use litellm_config::{Config, Environment, LitellmRole};
use litellm_env::Lookup;
use litellm_gateway_auth::Auth;
use litellm_gateway_auth_core::{Allowlists, Model};
use litellm_router_core::{
    Router,
    registry::{DeploymentFilter, ResolveScope},
};
use serde_json::Value;

use super::Registered;
use crate::{
    host::NativeRows,
    middleware::{
        gzip::{gzipped, is_gzip_accepted},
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
        let message = formatted(line);
        match line.level {
            Level::Debug => tracing::debug!(callback = NAME, "{message}"),
            Level::Error => tracing::error!(callback = NAME, "{message}"),
        }
    }
}

/// `format % args` for the `%s` placeholders the logger writes.
fn formatted(line: &LogLine) -> String {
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
    logger: Prometheus,
    manifest: Manifest,
    is_created_written: bool,
}

impl Metrics {
    /// The logger's families with its default settings, and whether a scrape writes the
    /// `_created` series, which `environment` decides. With `PROMETHEUS_MULTIPROC_DIR` every
    /// series is also written to this process's files there, where Python's workers write
    /// theirs, so `MultiProcessCollector` merges them.
    pub fn new(
        environment: &dyn Lookup,
        variables: &Environment,
    ) -> Result<Arc<Self>, FamiliesError> {
        let files = variables
            .prometheus_multiproc_dir
            .as_ref()
            .map(|directory| Files::new(directory, std::process::id()));
        let store = default_store(
            SeriesLimits::default(),
            Box::new(SystemClock::default()),
            files,
        )?;
        Ok(Arc::new(Self::over(
            store,
            exposition::is_created_written(environment.get(DISABLE_CREATED).as_deref()),
        )))
    }

    fn over(store: Store, is_created_written: bool) -> Self {
        Self {
            logger: Prometheus::new(Arc::new(store), Arc::new(Logged), false),
            manifest: Manifest {
                selection: Selection {
                    activation: Activation::Required,
                    ..Selection::named(NAME)
                },
                subscriptions: vec![
                    Subscription {
                        reads: attempt_reads(),
                        ..Subscription::on(Hook::AttemptEnded)
                    },
                    Subscription {
                        reads: failure_reads(),
                        ..Subscription::on(Hook::PostCallFailure)
                    },
                ],
                has_request_state: false,
            },
            is_created_written,
        }
    }

    /// The logger as a callback of a config whose model names `router` recognizes.
    pub(crate) fn registered(self: &Arc<Self>, router: Router) -> Registered {
        let recording = Recording {
            metrics: self.clone(),
            is_recognized: Box::new(move |name| is_recognized(&router, name)),
        };
        Registered::from(Arc::new(recording) as Arc<dyn litellm_callbacks::ErasedCallback>)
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

/// The logger as one config's callback: the process's metrics, and the config's router, which
/// says whether a model the client named is labelled with its own name.
struct Recording {
    metrics: Arc<Metrics>,
    is_recognized: Box<Recognized>,
}

impl Callback for Recording {
    type State = ();

    fn manifest(&self) -> &Manifest {
        &self.metrics.manifest
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        _state: Option<&'a Self::State>,
    ) -> BoxFuture<'a, HookOutput> {
        Box::pin(async move {
            match input.hook {
                Hook::AttemptEnded => {
                    let logger = &self.metrics.logger;
                    logger.attempt_ended(input, &Settings::default())?;
                    logger.deployment_failed(input, &Settings::default(), &*self.is_recognized)?;
                }
                Hook::PostCallFailure => {
                    self.metrics.logger.post_call_failure(
                        input,
                        &Settings::default(),
                        &*self.is_recognized,
                    )?;
                }
                _ => {}
            }
            Ok(None)
        })
    }
}

/// `/metrics` as the proxy mounts it, behind `PrometheusAuthMiddleware`, which authenticates every
/// scrape unless `require_auth_for_metrics_endpoint` is `false`. The app is mounted at
/// `/metrics/`, so Starlette redirects `/metrics` there. Mounted in both modes when the config
/// registers the logger, and `admit` decides whether this app answers a scrape.
pub(crate) fn router(
    metrics: Arc<Metrics>,
    auth: Auth<NativeRows>,
    config: &Config,
) -> axum::Router {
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
        authorized,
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
    auth: Auth<NativeRows>,
    allowlists: Arc<Allowlists>,
}

/// The proxy answers a scrape its auth refuses 401 with why, as a JSON string. An address or a
/// route `general_settings.allowed_ips` or `allowed_routes` leaves out is refused before the
/// credential is read, as `pre_db_read_auth_checks` refuses it, on the path without its root
/// path. A key that is no proxy admin is refused, as the proxy's route checks refuse it a route
/// that is no LLM route.
async fn authorized(
    State(ScrapeAuth { auth, allowlists }): State<ScrapeAuth>,
    request: Request,
    next: Next,
) -> Response {
    let (parts, body) = request.into_parts();
    let listed = request_allowlist::checked(
        &allowlists,
        parts.uri.path(),
        &parts.headers,
        &parts.extensions,
    );
    let why = match listed {
        Err(denial) => denial.to_string(),
        Ok(()) => match auth.authenticate_parts(&parts, Model::Named(None)).await {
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
        if is_gzip { gzipped(&text) } else { Ok(text) }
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
    use rstest::rstest;

    use super::*;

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
        assert_eq!(formatted(&line), expected);
    }
}
