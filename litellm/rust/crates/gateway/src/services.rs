//! `litellm_settings.service_callback: [prometheus_system]`: every call the gateway's Redis clients
//! and database pools make is recorded into the process's metrics, as Python's
//! `PrometheusServicesLogger` records the calls `RedisCache`, the Rust Redis client it hosts and
//! its SQLx pools report. The decision is read once at boot, like the clients and pools it reports
//! for, which a reload keeps.

use std::{sync::Arc, time::Duration};

use litellm_call_scope::spawn_detached_on;

use litellm_callbacks_prometheus::StoreError;
use litellm_callbacks_prometheus::services::{
    BreakerFailure, Service, ServiceCall, ServiceOutcome, Services,
};
use litellm_circuit_breaker::{State, Transition};
use litellm_config::{Config, Value};
use litellm_db::{Observer, Outcome, QueryEvent};
use litellm_gateway_auth_core::{Caller, Credential};
use litellm_inference::outbound::ExchangeObserver;
use litellm_redis_client::{
    CallEvent, FailureKind, Operation, Outcome as RedisOutcome, RedisEvents,
};
use litellm_redis_connect::RedisHosts;
use tokio::runtime::Handle;

use crate::host::RustRows;

/// The `service_callback` entry for the Prometheus services logger.
const PROMETHEUS_SYSTEM: &str = "prometheus_system";

/// What Python names a failed native database call by.
const DATABASE_ERROR_CLASS: &str = "NativeDatabaseError";

/// Whether the config's `service_callback` is `prometheus_system` alone, the one service callback
/// the gateway records.
pub(crate) fn is_prometheus_system(config: &Config) -> bool {
    is_prometheus_system_alone(config.litellm_settings.service_callback.as_ref())
}

/// Whether `service_callback` is the list `[prometheus_system]`.
pub(crate) fn is_prometheus_system_alone(service_callback: Option<&Value>) -> bool {
    matches!(
        service_callback,
        Some(Value::Sequence(callbacks))
            if matches!(callbacks.as_slice(), [Value::String(name)] if name == PROMETHEUS_SYSTEM)
    )
}

/// Python records a pre-call callback's turn only when it took longer than this.
const SLOW_PRE_CALL: Duration = Duration::from_millis(10);

/// The request's preparation before its pre-call callbacks, which Python records on every
/// request as `add_litellm_data_to_request`.
pub(crate) fn request_prepared(services: &Services, took: Duration) {
    pre_call(services, took);
}

/// One pre-call callback's turn that neither refused nor failed the call, recorded only when it
/// was slow, as Python records it.
pub(crate) fn pre_call_ran(services: &Services, took: Duration) {
    if took > SLOW_PRE_CALL {
        pre_call(services, took);
    }
}

fn pre_call(services: &Services, took: Duration) {
    record(
        services,
        &ServiceCall {
            service: Service::ProxyPreCall,
            duration: took,
            outcome: ServiceOutcome::Succeeded,
        },
    );
}

fn record(services: &Services, call: &ServiceCall) {
    let service: &'static str = call.service.into();
    recorded(services.record(call), service);
}

fn recorded(result: Result<(), StoreError>, what: &str) {
    if let Err(error) = result {
        tracing::warn!(%error, "recording {what} failed");
    }
}

/// One caller `admit` authenticated and hands the route, recorded as Python's `auth` service.
/// Python's `return_user_api_key_auth_obj` records `auth` for a virtual key, its own or one a JWT
/// maps to, and for the master key whose admin identity it has not cached. The Rust host caches
/// none, so every master key is that one. A JWT acting as itself records nothing.
pub(crate) fn authenticated(services: &Services, caller: &Caller<RustRows>, took: Duration) {
    if matches!(caller.credential, Credential::Jwt { .. }) {
        return;
    }
    record(
        services,
        &ServiceCall {
            service: Service::Auth,
            duration: took,
            outcome: ServiceOutcome::Succeeded,
        },
    );
}

/// Each HTTP exchange a route makes with a provider, recorded as Python's `self` service: one
/// success with how long it took, failed or not, as Python's timed `AsyncHTTPHandler.post` records
/// `ServiceTypes.LITELLM` from a `finally`.
pub(crate) struct ProviderCalls {
    pub(crate) services: Arc<Services>,
}

impl ExchangeObserver for ProviderCalls {
    fn exchanged(&self, took: Duration) {
        record(
            &self.services,
            &ServiceCall {
                service: Service::Provider,
                duration: took,
                outcome: ServiceOutcome::Succeeded,
            },
        );
    }
}

/// The database's round trips, logged at debug and recorded when `services` is set.
pub(crate) struct DatabaseEvents {
    pub(crate) services: Option<Arc<Services>>,
}

impl Observer for DatabaseEvents {
    fn record(&self, event: QueryEvent) {
        let failed = matches!(event.outcome, Outcome::Failed(_));
        tracing::debug!(
            call = event.call.call_type,
            table = event.call.table,
            duration = ?event.duration,
            failed,
            "database operation"
        );
        let Some(services) = &self.services else {
            return;
        };
        let outcome = match failed {
            false => ServiceOutcome::Succeeded,
            true => ServiceOutcome::Failed {
                error_class: DATABASE_ERROR_CLASS,
                function_name: event.call.call_type,
            },
        };
        record(
            services,
            &ServiceCall {
                service: Service::Postgres,
                duration: event.duration,
                outcome,
            },
        );
    }
}

/// The Redis clients' calls and their breakers' transitions, handed to `logged` and recorded when
/// `services` is set, with the breaker state gauge read from the breakers `hosts` holds. A
/// transition is recorded on `runtime`, since its observer runs under the breaker's lock and a
/// metrics write can grow the multiprocess file.
pub(crate) struct RedisCalls {
    pub(crate) logged: Arc<dyn RedisEvents>,
    pub(crate) services: Option<Arc<Services>>,
    pub(crate) hosts: Arc<RedisHosts>,
    pub(crate) runtime: Handle,
}

impl RedisCalls {
    /// Sets the breaker state gauge from every breaker `hosts` holds, as Python's logger does when
    /// it starts and on every breaker hook.
    pub(crate) fn record_breaker_phases(&self) {
        if let Some(services) = &self.services {
            record_breaker_phases(services, &self.hosts);
        }
    }
}

fn record_breaker_phases(services: &Services, hosts: &RedisHosts) {
    recorded(
        services.record_breaker_phases(&hosts.breaker_phases()),
        "the redis circuit breaker states",
    );
}

/// The failure Python's breaker hook counts for a failed call. Only a Redis that did not answer
/// counts.
fn breaker_failure(kind: FailureKind) -> Option<BreakerFailure> {
    match kind {
        FailureKind::Timeout => Some(BreakerFailure::Timeout),
        FailureKind::Transport => Some(BreakerFailure::Connectivity),
        FailureKind::Server | FailureKind::Decode | FailureKind::BreakerOpen => None,
    }
}

/// The redis-py exception class `RedisCache` would have caught, so `error_class` keeps its
/// labels. A call the open breaker refused never reached Redis and is not recorded.
fn error_class(kind: FailureKind) -> Option<&'static str> {
    match kind {
        FailureKind::Timeout => Some("TimeoutError"),
        FailureKind::Transport => Some("ConnectionError"),
        FailureKind::Server => Some("ResponseError"),
        FailureKind::Decode => Some("InvalidResponse"),
        FailureKind::BreakerOpen => None,
    }
}

fn call_type(operation: Operation) -> &'static str {
    match operation {
        Operation::Command(name) => name,
        Operation::Script => "eval",
        Operation::Pipeline { .. } => "pipeline",
    }
}

impl RedisEvents for RedisCalls {
    fn call(&self, event: &CallEvent) {
        self.logged.call(event);
        let Some(services) = &self.services else {
            return;
        };
        let outcome = match event.outcome {
            RedisOutcome::Succeeded => ServiceOutcome::Succeeded,
            RedisOutcome::Failed(kind) => match error_class(kind) {
                Some(error_class) => ServiceOutcome::Failed {
                    error_class,
                    function_name: call_type(event.operation),
                },
                None => return,
            },
        };
        record(
            services,
            &ServiceCall {
                service: Service::Redis,
                duration: event.duration,
                outcome,
            },
        );
        if let RedisOutcome::Failed(kind) = event.outcome
            && let Some(failure) = breaker_failure(kind)
        {
            recorded(
                services.record_breaker_failure(failure),
                "a redis circuit breaker failure",
            );
        }
    }

    fn breaker(&self, transition: &Transition<State>) {
        self.logged.breaker(transition);
        let Some(services) = self.services.clone() else {
            return;
        };
        let hosts = self.hosts.clone();
        let to = transition.to.phase();
        spawn_detached_on(&self.runtime, async move {
            record_breaker_phases(&services, &hosts);
            recorded(
                services.record_breaker_transition(to),
                "a redis circuit breaker transition",
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use litellm_callbacks_prometheus::{
        ManualClock, SeriesLimits,
        exposition::{Scrape, render},
        families::default_store,
    };
    use litellm_db::Call;
    use litellm_redis_client::commands;
    use litellm_redis_testing::{RedisServer, eventually};
    use rstest::{fixture, rstest};

    use super::*;

    #[fixture]
    fn store() -> Arc<litellm_callbacks_prometheus::Store> {
        Arc::new(
            default_store(
                SeriesLimits::default(),
                Box::new(ManualClock::default()),
                None,
                false,
            )
            .unwrap_or_else(|error| panic!("{error}")),
        )
    }

    fn services(store: &Arc<litellm_callbacks_prometheus::Store>) -> Arc<Services> {
        Arc::new(Services::register(store.clone()).unwrap_or_else(|error| panic!("{error}")))
    }

    fn scrape(store: &litellm_callbacks_prometheus::Store) -> String {
        render(
            store,
            &Scrape {
                names: Vec::new(),
                is_created_written: false,
            },
        )
    }

    struct Silent;

    impl RedisEvents for Silent {
        fn call(&self, _: &CallEvent) {}

        fn breaker(&self, _: &Transition<State>) {}
    }

    fn redis_call(operation: Operation, outcome: RedisOutcome) -> CallEvent {
        CallEvent {
            operation,
            duration: Duration::from_millis(3),
            outcome,
        }
    }

    fn breaker_series(text: &str) -> Vec<&str> {
        text.lines()
            .filter(|line| line.starts_with("litellm_redis_circuit_breaker_"))
            .collect()
    }

    fn redis_calls(store: &Arc<litellm_callbacks_prometheus::Store>) -> RedisCalls {
        RedisCalls {
            logged: Arc::new(Silent),
            services: Some(services(store)),
            hosts: Arc::new(RedisHosts::default()),
            runtime: Handle::current(),
        }
    }

    #[rstest]
    #[case::timeout(FailureKind::Timeout, "timeout")]
    #[case::transport(FailureKind::Transport, "connectivity")]
    #[tokio::test]
    async fn a_redis_that_did_not_answer_counts_a_breaker_failure(
        store: Arc<litellm_callbacks_prometheus::Store>,
        #[case] kind: FailureKind,
        #[case] failure_class: &str,
    ) {
        redis_calls(&store).call(&redis_call(
            Operation::Command("GET"),
            RedisOutcome::Failed(kind),
        ));
        assert_eq!(
            breaker_series(&scrape(&store)),
            vec![format!(
                "litellm_redis_circuit_breaker_failures_total{{failure_class=\"{failure_class}\"}} 1.0"
            )]
        );
    }

    #[rstest]
    #[case::server(FailureKind::Server)]
    #[case::decode(FailureKind::Decode)]
    #[case::breaker_open(FailureKind::BreakerOpen)]
    #[tokio::test]
    async fn a_redis_that_answered_or_was_never_called_counts_no_breaker_failure(
        store: Arc<litellm_callbacks_prometheus::Store>,
        #[case] kind: FailureKind,
    ) {
        redis_calls(&store).call(&redis_call(
            Operation::Command("GET"),
            RedisOutcome::Failed(kind),
        ));
        assert_eq!(breaker_series(&scrape(&store)), Vec::<&str>::new());
    }

    async fn connected(
        store: &Arc<litellm_callbacks_prometheus::Store>,
        yaml: &str,
    ) -> crate::redis::RedisClients {
        let config = Config::from_yaml(yaml).unwrap_or_else(|error| panic!("{error}"));
        let environment = Arc::new(|name: &str| match name {
            "REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD" => Some("1".to_owned()),
            "REDIS_CIRCUIT_BREAKER_TIMEOUT_MIN_DURATION" => Some("0".to_owned()),
            _ => None,
        });
        let resources =
            crate::Resources::over(&config, environment).unwrap_or_else(|error| panic!("{error}"));
        crate::redis::connect(&config, &resources, Some(services(store)))
            .await
            .unwrap_or_else(|error| panic!("{error}"))
    }

    fn gauge(closed: u8, open: u8, half_open: u8) -> [String; 3] {
        [
            format!("litellm_redis_circuit_breaker_state{{state=\"closed\"}} {closed}.0"),
            format!("litellm_redis_circuit_breaker_state{{state=\"open\"}} {open}.0"),
            format!("litellm_redis_circuit_breaker_state{{state=\"half_open\"}} {half_open}.0"),
        ]
    }

    #[rstest]
    #[tokio::test]
    async fn every_breaker_state_is_reported_at_boot_without_a_redis(
        store: Arc<litellm_callbacks_prometheus::Store>,
    ) {
        connected(&store, "litellm_settings: {}\n").await;
        assert_eq!(breaker_series(&scrape(&store)), gauge(0, 0, 0));
    }

    #[derive(Clone, Copy, Debug)]
    enum Outage {
        Frozen,
        Stopped,
    }

    #[rstest]
    #[case::timeout(Outage::Frozen, "timeout")]
    #[case::transport(Outage::Stopped, "connectivity")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_redis_outage_opens_the_breaker_and_is_recorded(
        store: Arc<litellm_callbacks_prometheus::Store>,
        #[case] outage: Outage,
        #[case] failure_class: &str,
    ) {
        let server = RedisServer::start()
            .await
            .unwrap_or_else(|error| panic!("{error}"));
        let clients = connected(
            &store,
            &format!(
                "general_settings:\n  coordination_redis:\n    host: 127.0.0.1\n    port: {}\n    socket_timeout: 0.5\n",
                server.port()
            ),
        )
        .await;
        assert_eq!(breaker_series(&scrape(&store)), gauge(1, 0, 0));
        let client = clients
            .coordination
            .unwrap_or_else(|| panic!("no coordination client"));

        match outage {
            Outage::Frozen => server.freeze().await,
            Outage::Stopped => server.stop().await,
        }
        .unwrap_or_else(|error| panic!("{error}"));
        let failed = client.send(commands::get::<String>("key")).await;

        assert!(failed.is_err());
        let [closed, open, half_open] = gauge(0, 1, 0);
        let expected = vec![
            closed,
            open,
            half_open,
            "litellm_redis_circuit_breaker_transitions_total{state=\"open\"} 1.0".to_owned(),
            format!(
                "litellm_redis_circuit_breaker_failures_total{{failure_class=\"{failure_class}\"}} 1.0"
            ),
        ];
        eventually(async || {
            let text = scrape(&store);
            (breaker_series(&text) == expected).then_some(())
        })
        .await;
    }

    #[rstest]
    #[case::alone("litellm_settings:\n  service_callback: [prometheus_system]\n", true)]
    #[case::one_string("litellm_settings:\n  service_callback: prometheus_system\n", false)]
    #[case::beside_another(
        "litellm_settings:\n  service_callback: [prometheus_system, datadog]\n",
        false
    )]
    #[case::another("litellm_settings:\n  service_callback: [datadog]\n", false)]
    #[case::empty("litellm_settings:\n  service_callback: []\n", false)]
    #[case::unset("litellm_settings: {}\n", false)]
    fn only_prometheus_system_alone_is_recorded(#[case] yaml: &str, #[case] expected: bool) {
        let config = Config::from_yaml(yaml).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(is_prometheus_system(&config), expected);
    }

    #[rstest]
    #[case::timeout(FailureKind::Timeout, "TimeoutError")]
    #[case::transport(FailureKind::Transport, "ConnectionError")]
    #[case::server(FailureKind::Server, "ResponseError")]
    #[case::decode(FailureKind::Decode, "InvalidResponse")]
    #[tokio::test]
    async fn a_failed_redis_call_is_counted_under_the_redis_py_class(
        store: Arc<litellm_callbacks_prometheus::Store>,
        #[case] kind: FailureKind,
        #[case] class: &str,
    ) {
        let calls = redis_calls(&store);
        calls.call(&redis_call(
            Operation::Command("GET"),
            RedisOutcome::Failed(kind),
        ));
        let text = scrape(&store);
        assert!(text.contains(&format!(
            "litellm_redis_failed_requests_total{{error_class=\"{class}\",function_name=\"GET\",redis=\"redis\"}} 1.0\n"
        )));
        assert!(text.contains("litellm_redis_total_requests_total{redis=\"redis\"} 1.0\n"));
    }

    #[rstest]
    #[tokio::test]
    async fn a_call_the_open_breaker_refused_is_not_recorded(
        store: Arc<litellm_callbacks_prometheus::Store>,
    ) {
        let calls = redis_calls(&store);
        calls.call(&redis_call(
            Operation::Command("GET"),
            RedisOutcome::Failed(FailureKind::BreakerOpen),
        ));
        assert!(!scrape(&store).contains("litellm_redis_total_requests_total{"));
    }

    #[rstest]
    #[case::script(Operation::Script, "eval")]
    #[case::pipeline(Operation::Pipeline { ops: 2 }, "pipeline")]
    #[tokio::test]
    async fn a_failed_script_or_pipeline_is_named_as_python_names_it(
        store: Arc<litellm_callbacks_prometheus::Store>,
        #[case] operation: Operation,
        #[case] function_name: &str,
    ) {
        let calls = redis_calls(&store);
        calls.call(&redis_call(
            operation,
            RedisOutcome::Failed(FailureKind::Server),
        ));
        assert!(scrape(&store).contains(&format!(
            "litellm_redis_failed_requests_total{{error_class=\"ResponseError\",function_name=\"{function_name}\",redis=\"redis\"}} 1.0\n"
        )));
    }

    #[rstest]
    #[tokio::test]
    async fn a_successful_redis_call_observes_its_latency(
        store: Arc<litellm_callbacks_prometheus::Store>,
    ) {
        let calls = redis_calls(&store);
        calls.call(&redis_call(
            Operation::Command("SET"),
            RedisOutcome::Succeeded,
        ));
        let text = scrape(&store);
        assert!(text.contains("litellm_redis_latency_count{redis=\"redis\"} 1.0\n"));
        assert!(text.contains("litellm_redis_total_requests_total{redis=\"redis\"} 1.0\n"));
    }

    #[rstest]
    #[case::succeeded(
        Outcome::Succeeded,
        "litellm_postgres_latency_count{postgres=\"postgres\"} 1.0\n"
    )]
    #[case::failed(
        Outcome::Failed("pool timed out".to_owned()),
        "litellm_postgres_failed_requests_total{error_class=\"NativeDatabaseError\",function_name=\"find_unique\",postgres=\"postgres\"} 1.0\n"
    )]
    fn a_database_round_trip_is_recorded_as_postgres(
        store: Arc<litellm_callbacks_prometheus::Store>,
        #[case] outcome: Outcome,
        #[case] series: &str,
    ) {
        let events = DatabaseEvents {
            services: Some(services(&store)),
        };
        events.record(QueryEvent {
            call: Call {
                call_type: "find_unique",
                table: Some("LiteLLM_VerificationToken"),
                operation: None,
            },
            started_at: std::time::SystemTime::UNIX_EPOCH,
            duration: Duration::from_millis(4),
            outcome,
        });
        let text = scrape(&store);
        assert!(text.contains(series));
        assert!(
            text.contains("litellm_postgres_total_requests_total{postgres=\"postgres\"} 1.0\n")
        );
    }

    #[derive(Default)]
    struct Fields(parking_lot::Mutex<Vec<String>>);

    impl tracing::field::Visit for &Fields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            self.0.lock().push(format!("{}={value:?}", field.name()));
        }
    }

    struct Logged(Arc<Fields>);

    impl tracing::Subscriber for Logged {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            event.record(&mut self.0.as_ref());
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    #[test]
    fn a_failed_database_call_is_logged_without_its_error_text() {
        let fields = Arc::new(Fields::default());
        tracing::subscriber::with_default(Logged(fields.clone()), || {
            DatabaseEvents { services: None }.record(QueryEvent {
                call: Call {
                    call_type: "find_unique",
                    table: Some("LiteLLM_VerificationToken"),
                    operation: None,
                },
                started_at: std::time::SystemTime::UNIX_EPOCH,
                duration: Duration::from_millis(4),
                outcome: Outcome::Failed("duplicate key value (someone@example.test)".to_owned()),
            });
        });
        let logged = fields.0.lock().join(" ");
        assert!(logged.contains("failed=true"), "{logged}");
        assert!(!logged.contains("someone@example.test"), "{logged}");
    }
}
