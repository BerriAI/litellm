//! `litellm_settings.service_callback: [prometheus_system]`: every round trip the gateway's
//! database pools make is recorded into the process's metrics, as Python's
//! `PrometheusServicesLogger` records the round trips its SQLx pools report. The decision is read
//! once at boot, like the pools it reports for, which a reload keeps.

use std::sync::Arc;

use litellm_callbacks_prometheus::services::{Service, ServiceCall, ServiceOutcome, Services};
use litellm_config::{Config, Value};
use litellm_db::{Observer, Outcome, QueryEvent};

/// The `service_callback` entry for the Prometheus services logger.
const PROMETHEUS_SYSTEM: &str = "prometheus_system";

/// What Python names a failed native database call by.
const DATABASE_ERROR_CLASS: &str = "NativeDatabaseError";

/// Whether the config's `service_callback` is `prometheus_system` alone, the one service callback
/// the gateway records.
pub(crate) fn is_prometheus_system(config: &Config) -> bool {
    matches!(
        config.litellm_settings.service_callback.as_deref(),
        Some([Value::String(name)]) if name == PROMETHEUS_SYSTEM
    )
}

fn record(services: &Services, call: &ServiceCall) {
    if let Err(error) = services.record(call) {
        tracing::warn!(service = ?call.service, %error, "recording a service call failed");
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use litellm_callbacks_prometheus::{
        ManualClock, SeriesLimits,
        exposition::{Scrape, render},
        families::default_store,
    };
    use litellm_db::Call;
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

    #[rstest]
    #[case::alone("litellm_settings:\n  service_callback: [prometheus_system]\n", true)]
    #[case::one_string("litellm_settings:\n  service_callback: prometheus_system\n", true)]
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
