use std::{
    convert::Infallible,
    error::Error,
    net::SocketAddr,
    path::Path,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, ServiceExt,
    extract::{Request, State},
    http::StatusCode,
    middleware::{Next, from_fn_with_state},
    response::{IntoResponse, Response},
};
use litellm_config::{Config, Environment};
use litellm_env::Lookup;
use litellm_gateway::{
    Admit, AppState, Companion, CostMapRefresh, Live, Loaded, Poller, PythonEnforced, Refused,
    Resources, Served, Source, StoredConfig, middleware::InFlight,
};
use litellm_tracing::{KeyLength, Level, Logger, Metadata, Record, Scrubbed, Sink};
use serde_json::json;
use tower::{Layer, Service};

mod process;

use process::{Mode, Process, Standalone};

struct StderrSink {
    level: Level,
}

impl Sink for StderrSink {
    fn is_enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= self.level && metadata.target().starts_with("litellm")
    }

    fn emit(&self, record: &Record) {
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        eprintln!(
            "{}",
            json!({
                "timestamp_ms": timestamp_ms,
                "level": record.metadata.level().as_str(),
                "target": record.metadata.target(),
                "message": record.message,
                "fields": record.fields,
            })
        );
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    litellm_gateway::install_crypto_provider();
    let process = Process::from_env(std::env::vars_os())?;
    let scrubbed = Scrubbed::new(
        StderrSink {
            level: process.log_level,
        },
        process.minimum_custom_key_length,
    );
    let key_length = scrubbed.key_length();
    Logger::new(scrubbed).install_global()?;
    match process.mode {
        Mode::InFrontOfPython(forward) => {
            in_front_of_python(forward, &process.environment, &key_length).await
        }
        Mode::Standalone(settings) => {
            standalone(
                settings,
                &process.environment,
                process.log_level,
                &key_length,
            )
            .await
        }
    }
}

/// The log is installed before the config is read, so it starts with the process's key length. The config's
/// environment can set it too, and authentication reads it from there, so the log follows once the config is in.
fn scrub_at_the_configs_key_length(key_length: &KeyLength, environment: &dyn Lookup) {
    if let Some(length) = environment
        .get("MINIMUM_CUSTOM_KEY_LENGTH")
        .as_deref()
        .and_then(process::key_length)
    {
        key_length.set(length);
    }
}

/// Serves in Rust the requests the gateway admits, on its own listener with nothing behind it.
async fn standalone(
    settings: Standalone,
    environment: &Environment,
    log_level: Level,
    key_length: &KeyLength,
) -> Result<(), Box<dyn Error>> {
    let Loaded {
        config,
        stored,
        source,
    } = litellm_gateway::load_config(settings.litellm_config).await?;
    let (state, admit) = alone_state(&config, environment, stored).await?;
    scrub_at_the_configs_key_length(key_length, &*state.environment);
    refresh_cost_map(environment, &state, &config).await?;
    let in_flight = InFlight::new();
    let live = Arc::new(Live::new(build_served(
        state,
        Some(Arc::new(admit)),
        &config,
        environment,
        &in_flight,
    )));
    let poller = start_config_poller(source, &config, &live, environment, &in_flight);
    let app = alone(live.clone());
    let listener = tokio::net::TcpListener::bind((settings.host.as_str(), settings.port)).await?;

    tracing::info!(address = %listener.local_addr()?, models = config.model_list.len(), log_level = %log_level, "gateway listening");

    let served = axum::serve(
        listener,
        ServiceExt::<Request>::into_make_service_with_connect_info::<SocketAddr>(app),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await;
    shut_down(poller, &live).await;
    Ok(served?)
}

/// The state standalone serves `config` from, which nothing enforces a setting only the Python
/// proxy enforces in, so the gateway does not start over one.
async fn alone_state(
    config: &Config,
    environment: &Environment,
    stored: StoredConfig,
) -> Result<(AppState, Admit), litellm_gateway::Error> {
    PythonEnforced::refuse_alone(config).inspect_err(|error| {
        tracing::error!(error = %litellm_error::Report::new(error), "the gateway cannot start");
    })?;
    let state = AppState::build(config, environment).await?;
    let admit = Admit::new(config, &state, stored, Companion::Alone);
    Ok((state, admit))
}

/// The Rust app with nothing behind it. `admit` sees every request first, as it does in front
/// of Python, and a request it refuses is answered 501 with why, since nothing else can serve it.
fn alone(
    live: Arc<Live>,
) -> impl Service<Request, Response = Response, Error = Infallible, Future: Send + 'static>
+ Clone
+ Send
+ 'static {
    from_fn_with_state(live.clone(), admitted_or_not_served).layer(live.rust())
}

async fn admitted_or_not_served(
    State(live): State<Arc<Live>>,
    request: Request,
    rust: Next,
) -> Response {
    match live.admit(request).await {
        Ok(request) => rust.run(request).await,
        Err((_, why)) => not_served(why),
    }
}

fn not_served(why: Refused) -> Response {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({"error": {
            "message": why.to_string(),
            "type": "not_implemented",
            "code": <&str>::from(why),
        }})),
    )
        .into_response()
}

/// The config Python runs with. `None` when Python loads no local file, and when the gateway cannot
/// load that file, because failing here would stop Python too.
async fn pythons_config(path: Option<&Path>) -> Option<Loaded> {
    match litellm_gateway::load_config(path?).await {
        Ok(loaded) => {
            tracing::info!(
                models = loaded.config.model_list.len(),
                stored = ?loaded.stored,
                "loaded the config file python runs with"
            );
            Some(loaded)
        }
        Err(error) => {
            tracing::error!(
                %error,
                "could not load the config file python runs with, so python answers every request"
            );
            None
        }
    }
}

/// The Rust app's state for the config Python runs with, and which requests it answers. When
/// that config cannot be loaded, or the Rust app cannot be built from it, the state is built
/// from an empty config and Python answers every request, because failing here would stop Python
/// too.
async fn rust_state(
    loaded: Option<Loaded>,
    environment: &Environment,
) -> Result<RustState, litellm_gateway::Error> {
    if let Some(Loaded {
        config,
        stored,
        source,
    }) = loaded
    {
        match admitted_state(&config, environment, stored).await {
            Ok((state, admit)) => {
                return Ok(RustState {
                    config,
                    state,
                    admit: Some(Arc::new(admit)),
                    source,
                });
            }
            Err(error) => tracing::error!(
                error = %litellm_error::Report::new(&error),
                "could not build the Rust app from the config python runs with, so python answers every request"
            ),
        }
    }
    let config = Config::default();
    let state = AppState::build(&config, environment).await?;
    Ok(RustState {
        config,
        state,
        admit: None,
        source: None,
    })
}

/// What the Rust app in front of Python is built from, and where the config stored in the
/// database is read again, which is only when the Rust app answers anything.
struct RustState {
    config: Config,
    state: AppState,
    admit: Option<Arc<Admit>>,
    source: Option<Source>,
}

async fn admitted_state(
    config: &Config,
    environment: &Environment,
    stored: StoredConfig,
) -> Result<(AppState, Admit), litellm_gateway::Error> {
    let resources = Resources::build(config)?;
    let state = AppState::over(config, environment, &resources).await?;
    let admit = Admit::new(config, &state, stored, Companion::Python);
    Ok((state, admit))
}

/// Serves in Rust the requests the gateway admits, in front of the Python proxy, which answers
/// everything else.
async fn in_front_of_python(
    forward: litellm_gateway_forward::Settings,
    environment: &Environment,
    key_length: &KeyLength,
) -> Result<(), Box<dyn Error>> {
    let stdin_closed = litellm_gateway_forward::input_closed(std::io::stdin());
    let loaded = pythons_config(forward.config.as_deref()).await;
    let RustState {
        config,
        state,
        admit,
        source,
    } = rust_state(loaded, environment).await?;
    scrub_at_the_configs_key_length(key_length, &*state.environment);
    if admit.is_some() {
        PythonEnforced::log_delegated(&config);
        refresh_cost_map(environment, &state, &config).await?;
    }
    let in_flight = InFlight::new();
    let live = Arc::new(Live::new(build_served(
        state,
        admit,
        &config,
        environment,
        &in_flight,
    )));
    let poller = start_config_poller(source, &config, &live, environment, &in_flight);
    let admitting = live.clone();
    let ran = litellm_gateway_forward::run(
        forward,
        live.clone().rust(),
        move |request| admitting.clone().admit(request),
        async move {
            tokio::select! { () = shutdown_signal() => (), () = stdin_closed => () }
        },
    )
    .await;
    shut_down(poller, &live).await;
    Ok(ran?)
}

/// Reads the config stored in the database again on the interval `config` sets, and on every
/// change the proxy announces on Redis, when boot read it from a database, and swaps `live` to each
/// config that changed. Both modes start it here, so they reload alike.
fn start_config_poller(
    source: Option<Source>,
    config: &Config,
    live: &Arc<Live>,
    environment: &Environment,
    in_flight: &InFlight,
) -> Option<Poller> {
    let rebuild = Rebuild::of(live, environment, in_flight)?;
    Some(source?.reload_on(
        litellm_gateway::reload_every(config),
        live.clone(),
        move |config, stored, current| rebuild.clone().build(config, stored, current),
    ))
}

/// How a reload of the gateway builds what it serves from a config, beside the Python proxy
/// exactly when boot was.
#[derive(Clone)]
struct Rebuild {
    companion: Companion,
    environment: Environment,
    in_flight: InFlight,
}

impl Rebuild {
    /// `None` when the Rust app `live` serves answers nothing, so a reload has nothing to build.
    fn of(live: &Live, environment: &Environment, in_flight: &InFlight) -> Option<Self> {
        Some(Self {
            companion: live.current().admit.as_ref()?.companion(),
            environment: environment.clone(),
            in_flight: in_flight.clone(),
        })
    }

    async fn build(
        self,
        config: Config,
        stored: StoredConfig,
        current: Arc<Served>,
    ) -> Result<Served, litellm_gateway::Error> {
        let state = current.state.next(&config).await?;
        let admit = Arc::new(Admit::new(&config, &state, stored, self.companion));
        Ok(build_served(
            state,
            Some(admit),
            &config,
            &self.environment,
            &self.in_flight,
        ))
    }
}

/// Stops the poller before the database pools close, so no read is left on a closed pool.
async fn shut_down(poller: Option<Poller>, live: &Live) {
    if let Some(poller) = poller {
        poller.stop().await;
    }
    live.current().state.close().await;
}

/// What both modes serve from `config`: the Rust app built from `state`, with `admit` deciding
/// which requests it answers. `in_flight` counts requests across every config the process serves.
fn build_served(
    state: AppState,
    admit: Option<Arc<Admit>>,
    config: &Config,
    environment: &Environment,
    in_flight: &InFlight,
) -> Served {
    let rust = rust(state.clone(), config, environment, in_flight);
    Served::new(state, admit, rust)
}

/// Installs a local cost map file before serving, and a remote one in the background once it is
/// read, as Python's import does.
async fn refresh_cost_map(
    environment: &Environment,
    state: &AppState,
    config: &Config,
) -> Result<(), litellm_gateway::Error> {
    if let Some(refresh) = CostMapRefresh::new(config, environment, state)? {
        refresh.start(state.clone()).await;
    }
    Ok(())
}

/// The Rust app, which both modes build here so they cannot differ in its layers. `admit` goes
/// around all of it in both.
fn rust(
    state: AppState,
    config: &Config,
    environment: &Environment,
    in_flight: &InFlight,
) -> impl Service<Request, Response = Response, Error = Infallible, Future: Send + 'static>
+ Clone
+ Send
+ Sync
+ 'static
+ use<> {
    use litellm_gateway::middleware::{global, root_path};
    let entitlements = state.entitlements.clone();
    let requests = state.gateway_requests.clone();
    let settings = middleware_settings(config, environment, &*state.environment);
    root_path::layer(root_path::Settings::from_environment(environment)).layer(global(
        litellm_gateway::router(state, config),
        &settings,
        entitlements,
        in_flight,
        requests,
    ))
}

fn middleware_settings(
    config: &Config,
    environment: &Environment,
    config_environment: &dyn Lookup,
) -> litellm_gateway::middleware::Settings {
    use litellm_gateway::middleware::{
        admission_control, body_limit, cors, decompression, security_headers,
    };
    litellm_gateway::middleware::Settings {
        admission_control: admission_control::Settings::from_general(&config.general_settings),
        security_headers: security_headers::Settings::from_environment(config_environment),
        cors: cors::Settings::from_environment(environment),
        body_limit: body_limit::Settings::from_general(&config.general_settings),
        decompression: decompression::Settings::from_environment(environment),
    }
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! { _ = tokio::signal::ctrl_c() => (), _ = terminate.recv() => () }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    // Windows support exists for local CLI runs only, the proxy is never deployed on Windows. The supervisor
    // stops the gateway with CTRL_BREAK_EVENT, which has to drain the same way SIGTERM does.
    #[cfg(windows)]
    {
        match tokio::signal::windows::ctrl_break() {
            Ok(mut ctrl_break) => {
                tokio::select! { _ = tokio::signal::ctrl_c() => (), _ = ctrl_break.recv() => () }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use rstest::rstest;
    use tempfile::NamedTempFile;

    use super::*;

    fn yaml(contents: &str) -> NamedTempFile {
        let mut file = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        file.write_all(contents.as_bytes()).unwrap();
        file
    }

    #[rstest]
    #[tokio::test]
    async fn the_config_file_python_runs_with_is_loaded() {
        litellm_gateway::install_crypto_provider();
        let file = yaml(
            "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n",
        );

        let loaded = pythons_config(Some(file.path())).await.unwrap();

        assert_eq!(loaded.config.model_list.len(), 1);
        assert_eq!(loaded.stored, StoredConfig::Unused);
    }

    #[rstest]
    #[tokio::test]
    async fn a_file_the_gateway_cannot_parse_is_not_loaded() {
        litellm_gateway::install_crypto_provider();
        let file = yaml("model_list: [unclosed\n");

        assert!(pythons_config(Some(file.path())).await.is_none());
    }

    #[rstest]
    #[case::no_local_file(None)]
    #[case::a_missing_file(Some("/nonexistent/litellm/config.yaml"))]
    #[tokio::test]
    async fn without_a_file_to_load_there_is_no_config(#[case] path: Option<&str>) {
        litellm_gateway::install_crypto_provider();

        assert!(pythons_config(path.map(Path::new)).await.is_none());
    }

    fn live(state: AppState, admit: Option<Arc<Admit>>, config: &Config) -> Arc<Live> {
        let served = build_served(
            state,
            admit,
            config,
            &Environment::default(),
            &InFlight::new(),
        );
        Arc::new(Live::new(served))
    }

    /// Why a master key caller's `/v1/messages` request is left to Python.
    async fn refused(state: &AppState, admit: Option<Arc<Admit>>) -> Option<&'static str> {
        let request = Request::post("/v1/messages")
            .header("authorization", "Bearer gateway-key")
            .body(axum::body::Body::empty())
            .unwrap();
        live(state.clone(), admit, &Config::default())
            .admit(request)
            .await
            .err()
            .map(|(_, why)| why.into())
    }

    /// Why `live` leaves a master key caller's `/v1/messages` request for `model` to Python.
    async fn refused_for(live: &Arc<Live>, model: &str) -> Option<&'static str> {
        let request = Request::post("/v1/messages")
            .header("authorization", "Bearer gateway-key")
            .body(axum::body::Body::from(format!(
                r#"{{"model":"{model}","max_tokens":8,"messages":[]}}"#
            )))
            .unwrap();
        live.clone()
            .admit(request)
            .await
            .err()
            .map(|(_, why)| why.into())
    }

    /// What the gateway in front of Python serves from the config file holding `yaml`.
    async fn from_the_file(yaml_text: &str) -> Served {
        let file = yaml(yaml_text);
        let environment = Environment::default();
        let RustState {
            config,
            state,
            admit,
            ..
        } = rust_state(pythons_config(Some(file.path())).await, &environment)
            .await
            .unwrap();
        build_served(state, admit, &config, &environment, &InFlight::new())
    }

    fn deploying(model: &str) -> String {
        format!(
            "model_list:\n  - model_name: {model}\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: provider-key\ngeneral_settings:\n  master_key: gateway-key\n"
        )
    }

    #[rstest]
    #[case::a_model_the_new_file_adds("sonnet", (Some("model"), None))]
    #[case::a_model_the_new_file_drops("claude", (None, Some("model")))]
    #[case::a_model_neither_file_deploys("gpt", (Some("model"), Some("model")))]
    #[tokio::test]
    async fn after_a_swap_admit_and_the_router_both_follow_the_new_config(
        #[case] model: &str,
        #[case] expected: (Option<&str>, Option<&str>),
    ) {
        litellm_gateway::install_crypto_provider();
        let live = Arc::new(Live::new(from_the_file(&deploying("claude")).await));
        let before = refused_for(&live, model).await;

        let next = from_the_file(&deploying("sonnet")).await;
        let replaced = live
            .swap(|_| async { Ok::<_, Infallible>(next) })
            .await
            .unwrap();
        let after = refused_for(&live, model).await;

        let current = live.current();
        let routed = current.state.inference.router.reach(model).is_some();
        assert_eq!(
            (before, after, routed),
            (expected.0, expected.1, after.is_none())
        );
        replaced.state.close().await;
        current.state.close().await;
    }

    #[rstest]
    #[case::a_setting_the_rust_app_does_not_honor(
        "litellm_settings:\n  cache: true\n",
        StoredConfig::Unused,
        "settings"
    )]
    #[case::a_config_the_rust_app_cannot_be_built_from(
        "general_settings:\n  coordination_redis:\n    host: coord\n    port: not-a-port\n",
        StoredConfig::Unused,
        "configuration"
    )]
    #[case::a_stored_config_the_gateway_could_not_read(
        "general_settings:\n  store_model_in_db: true\n",
        StoredConfig::Unread,
        "db_config_not_loaded"
    )]
    #[tokio::test]
    async fn python_answers_every_request_of_a_config_the_rust_app_does_not_run(
        #[case] settings: &str,
        #[case] stored: StoredConfig,
        #[case] why: &str,
    ) {
        litellm_gateway::install_crypto_provider();
        let config = Config::from_yaml(&format!(
            "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n{settings}"
        ))
        .unwrap();

        let RustState { state, admit, .. } = rust_state(
            Some(Loaded {
                config,
                stored,
                source: None,
            }),
            &Environment::default(),
        )
        .await
        .unwrap();

        assert_eq!(refused(&state, admit).await, Some(why));
        state.close().await;
    }

    #[rstest]
    #[case::an_admitted_request("/v1/messages", StoredConfig::Unused, (StatusCode::OK, None))]
    #[case::a_stored_config_layered_in(
        "/v1/messages",
        StoredConfig::Loaded(litellm_repositories::StoredObjects::default()),
        (StatusCode::OK, None)
    )]
    #[case::a_refused_request(
        "/v1/chat/completions",
        StoredConfig::Unused,
        (StatusCode::NOT_IMPLEMENTED, Some("route"))
    )]
    #[case::a_stored_config_the_gateway_could_not_read(
        "/v1/messages",
        StoredConfig::Unread,
        (StatusCode::NOT_IMPLEMENTED, Some("db_config_not_loaded"))
    )]
    #[tokio::test]
    async fn standalone_answers_a_request_admit_refuses_with_a_501_that_says_why(
        #[case] path: &str,
        #[case] stored: StoredConfig,
        #[case] expected: (StatusCode, Option<&str>),
    ) {
        litellm_gateway::install_crypto_provider();
        let config = Config::from_yaml(
            "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: provider-key\ngeneral_settings:\n  master_key: gateway-key\n  supported_db_objects: [models]\n",
        )
        .unwrap();
        let RustState { state, admit, .. } = rust_state(
            Some(Loaded {
                config,
                stored,
                source: None,
            }),
            &Environment::default(),
        )
        .await
        .unwrap();
        let rust = tower::service_fn(|_: Request| async {
            Ok::<_, Infallible>(Response::new(axum::body::Body::empty()))
        });
        let request = Request::post(path)
            .header("authorization", "Bearer gateway-key")
            .body(axum::body::Body::from(
                r#"{"model":"claude","max_tokens":8,"messages":[]}"#,
            ))
            .unwrap();

        let live = Arc::new(Live::new(Served::new(state.clone(), admit, rust)));
        let response = tower::ServiceExt::oneshot(alone(live), request)
            .await
            .unwrap();

        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let code = serde_json::from_slice::<serde_json::Value>(&body)
            .ok()
            .and_then(|body| body["error"]["code"].as_str().map(str::to_owned));
        assert_eq!((status, code.as_deref()), expected);
        state.close().await;
    }

    /// A config file with nothing stored in a database beside it.
    fn unstored(config: Config) -> Loaded {
        Loaded {
            config,
            stored: StoredConfig::Unused,
            source: None,
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Front {
        Nothing,
        Python,
    }

    fn retaining_spend_logs(model: &str) -> Config {
        Config::from_yaml(&format!(
            "{}  maximum_spend_logs_retention_period: 7d\n",
            deploying(model)
        ))
        .unwrap()
    }

    #[rstest]
    #[tokio::test]
    async fn standalone_does_not_start_over_a_setting_only_python_enforces() {
        litellm_gateway::install_crypto_provider();

        let booted = alone_state(
            &retaining_spend_logs("claude"),
            &Environment::default(),
            StoredConfig::Unused,
        )
        .await;

        assert!(matches!(
            booted,
            Err(litellm_gateway::Error::PythonEnforced(_))
        ));
    }

    #[rstest]
    #[case::standalone(Front::Nothing, Some("settings"))]
    #[case::in_front_of_python(Front::Python, None)]
    #[tokio::test]
    async fn a_reload_that_brings_in_a_setting_only_python_enforces_is_served_only_beside_python(
        #[case] front: Front,
        #[case] refused: Option<&str>,
    ) {
        litellm_gateway::install_crypto_provider();
        let environment = Environment::default();
        let config = Config::from_yaml(&deploying("claude")).unwrap();
        let (state, admit) = match front {
            Front::Nothing => alone_state(&config, &environment, StoredConfig::Unused).await,
            Front::Python => admitted_state(&config, &environment, StoredConfig::Unused).await,
        }
        .unwrap();
        let in_flight = InFlight::new();
        let live = Arc::new(Live::new(build_served(
            state,
            Some(Arc::new(admit)),
            &config,
            &environment,
            &in_flight,
        )));
        let rebuild = Rebuild::of(&live, &environment, &in_flight).unwrap();

        let replaced = live
            .swap(|current| {
                rebuild.build(
                    retaining_spend_logs("claude"),
                    StoredConfig::Unused,
                    current,
                )
            })
            .await
            .unwrap();

        assert_eq!(refused_for(&live, "claude").await, refused);
        replaced.state.close().await;
        live.current().state.close().await;
    }

    /// What the client gets for `request`, with `general` added to the config's
    /// `general_settings`, through `alone` with nothing in front, and through what
    /// `in_front_of_python` hands `gateway-forward` in front of Python, where a request `admitted`
    /// refuses is Python's.
    async fn status_for(front: Front, general: &str, request: Request) -> Option<StatusCode> {
        litellm_gateway::install_crypto_provider();
        let config = Config::from_yaml(&format!(
            "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: provider-key\n      api_base: http://127.0.0.1:9\ngeneral_settings:\n  master_key: gateway-key\n{general}"
        ))
        .unwrap();
        let environment = Environment::default();
        let RustState {
            config,
            state,
            admit,
            ..
        } = rust_state(Some(unstored(config)), &environment)
            .await
            .unwrap();
        let live = Arc::new(Live::new(build_served(
            state.clone(),
            admit,
            &config,
            &environment,
            &InFlight::new(),
        )));
        let status = match front {
            Front::Nothing => Some(
                tower::ServiceExt::oneshot(alone(live), request)
                    .await
                    .unwrap()
                    .status(),
            ),
            Front::Python => match live.clone().admit(request).await {
                Ok(request) => Some(
                    tower::ServiceExt::oneshot(live.rust(), request)
                        .await
                        .unwrap()
                        .status(),
                ),
                Err(_) => None,
            },
        };
        state.close().await;
        status
    }

    fn sent_from(peer: &str, forwarded_for: Option<&str>) -> Request {
        forwarded_for
            .into_iter()
            .fold(Request::post("/v1/messages"), |request, value| {
                request.header("x-forwarded-for", value)
            })
            .header("authorization", "Bearer gateway-key")
            .header("content-type", "application/json")
            .extension(axum::extract::ConnectInfo(SocketAddr::new(
                peer.parse().unwrap(),
                50000,
            )))
            .body(axum::body::Body::from(
                r#"{"model":"claude","max_tokens":8,"messages":[]}"#,
            ))
            .unwrap()
    }

    #[rstest]
    #[case::an_unlisted_route("  allowed_routes: [/health]\n", "10.0.0.1", None)]
    #[case::an_unlisted_peer("  allowed_ips: [10.0.0.1]\n", "10.0.0.9", None)]
    #[case::an_unlisted_forwarded_address(
        "  allowed_ips: [10.0.0.1]\n  use_x_forwarded_for: true\n",
        "10.0.0.1",
        Some("10.0.0.9")
    )]
    #[tokio::test]
    async fn the_rust_app_answers_the_proxys_403_for_what_the_allowlists_leave_out(
        #[values(Front::Nothing, Front::Python)] front: Front,
        #[case] general: &str,
        #[case] peer: &str,
        #[case] forwarded_for: Option<&str>,
    ) {
        assert_eq!(
            status_for(front, general, sent_from(peer, forwarded_for)).await,
            Some(StatusCode::FORBIDDEN)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_listed_address_is_served_in_rust(
        #[values(Front::Nothing, Front::Python)] front: Front,
    ) {
        assert_eq!(
            status_for(
                front,
                "  allowed_ips: [10.0.0.1]\n",
                sent_from("10.0.0.1", None)
            )
            .await,
            Some(StatusCode::INTERNAL_SERVER_ERROR)
        );
    }

    /// With `use_x_forwarded_for` off, the address Python checks is one its server resolved from
    /// the header the gateway does not read.
    #[rstest]
    #[tokio::test]
    async fn a_forwarded_address_python_resolves_itself_is_left_to_python() {
        assert_eq!(
            status_for(
                Front::Python,
                "  allowed_ips: [10.0.0.1]\n",
                sent_from("10.0.0.9", Some("10.0.0.1"))
            )
            .await,
            None
        );
    }

    /// A request admit sends to Python never reaches the Rust routes, so the route's failure
    /// hooks never run for it and the spend log callback writes no failure row for it: Python
    /// writes its own.
    #[rstest]
    #[tokio::test]
    async fn a_request_admit_sends_to_python_never_reaches_a_rust_route() {
        litellm_gateway::install_crypto_provider();
        let config = Config::from_yaml(
            "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: provider-key\ngeneral_settings:\n  master_key: gateway-key\n  disable_error_logs: true\n",
        )
        .unwrap();
        let RustState { state, admit, .. } =
            rust_state(Some(unstored(config)), &Environment::default())
                .await
                .unwrap();
        let reached = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = reached.clone();
        let rust = tower::service_fn(move |_: Request| {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async { Ok::<_, Infallible>(Response::new(axum::body::Body::empty())) }
        });
        let request = Request::post("/v1/messages")
            .header("authorization", "Bearer gateway-key")
            .body(axum::body::Body::from(
                r#"{"model":"claude","max_tokens":8,"messages":[]}"#,
            ))
            .unwrap();

        let live = Arc::new(Live::new(Served::new(state.clone(), admit, rust)));
        let response = tower::ServiceExt::oneshot(alone(live), request)
            .await
            .unwrap();

        assert_eq!(
            (
                response.status(),
                reached.load(std::sync::atomic::Ordering::SeqCst)
            ),
            (StatusCode::NOT_IMPLEMENTED, 0)
        );
        state.close().await;
    }

    #[rstest]
    #[tokio::test]
    async fn without_a_config_python_answers_every_request() {
        litellm_gateway::install_crypto_provider();

        let RustState { state, admit, .. } =
            rust_state(None, &Environment::default()).await.unwrap();

        assert_eq!(refused(&state, admit).await, Some("configuration"));
        state.close().await;
    }

    struct Lines(std::sync::mpsc::Sender<String>);

    impl Sink for Lines {
        fn is_enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }

        fn emit(&self, record: &Record) {
            self.0.send(record.message.clone()).unwrap();
        }
    }

    #[rstest]
    #[case::unset("model_list: []\n", "key sk-abcde rejected")]
    #[case::config_environment_variables(
        "model_list: []\nenvironment_variables:\n  MINIMUM_CUSTOM_KEY_LENGTH: \"8\"\n",
        "key REDACTED rejected"
    )]
    #[tokio::test]
    async fn the_log_scrubs_keys_at_the_length_the_config_exports(
        #[case] yaml: &str,
        #[case] logged: &str,
    ) {
        litellm_gateway::install_crypto_provider();
        let config = Config::from_yaml(yaml).unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        let (sender, lines) = std::sync::mpsc::channel();
        let scrubbed = Scrubbed::new(Lines(sender), 16);
        let key_length = scrubbed.key_length();
        let logger = Logger::new(scrubbed);

        scrub_at_the_configs_key_length(&key_length, &*state.environment);
        logger.scope(|| tracing::warn!("key sk-abcde rejected"));

        state.close().await;
        assert_eq!(lines.try_recv().unwrap(), logged);
    }

    #[rstest]
    #[case::unset("model_list: []\n", None)]
    #[case::config_environment_variables(
        "model_list: []\nenvironment_variables:\n  LITELLM_ENABLE_HSTS: \"true\"\n",
        Some("max-age=31536000; includeSubDomains")
    )]
    #[tokio::test]
    async fn hsts_is_read_after_the_config_exports_its_environment_variables(
        #[case] yaml: &str,
        #[case] expected: Option<&str>,
    ) {
        use tower::ServiceExt;
        litellm_gateway::install_crypto_provider();
        let config = Config::from_yaml(yaml).unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();

        let response = rust(
            state.clone(),
            &config,
            &Environment::default(),
            &InFlight::new(),
        )
        .oneshot(
            Request::get("/health/readiness")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

        state.close().await;
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::STRICT_TRANSPORT_SECURITY)
                .map(|value| value.to_str().unwrap()),
            expected
        );
    }
}
