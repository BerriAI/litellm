//! Python LiteLLM's `PrometheusServicesLogger`, which `litellm_settings.service_callback:
//! [prometheus_system]` turns on: the families it declares, recorded from the Python logger into
//! `service_families.json` and checked against it by
//! `tests/unit/integrations/test_prometheus_services_rust_families.py`, and what one call to a
//! service records in them.
//!
//! A call that succeeded observes its latency and counts one request. A failed one counts one
//! request and one failure under its error class and call type, and observes no latency, as
//! `async_service_failure_hook` does.

use std::{sync::Arc, time::Duration};

use serde::Deserialize;
use strum::VariantArray;

use crate::{
    families::{Declared, FamiliesError, register},
    store::{FamilyId, Op, Store, StoreError},
};

const SERVICE_FAMILIES: &str = include_str!("../service_families.json");

#[derive(Deserialize)]
struct Table {
    families: Vec<Declared>,
}

/// A service whose calls the Rust gateway records, named as Python's `ServiceTypes` value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
pub enum Service {
    /// `ServiceTypes.REDIS`.
    #[strum(serialize = "redis")]
    Redis,
    /// `ServiceTypes.DB`.
    #[strum(serialize = "postgres")]
    Postgres,
    /// `ServiceTypes.PROXY_PRE_CALL`.
    #[strum(serialize = "proxy_pre_call")]
    ProxyPreCall,
    /// `ServiceTypes.AUTH`.
    #[strum(serialize = "auth")]
    Auth,
    /// `ServiceTypes.LITELLM`, the call to the provider.
    #[strum(serialize = "self")]
    Provider,
}

/// How one call to a service ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceOutcome<'a> {
    /// It succeeded.
    Succeeded,
    /// It failed, with the exception class Python names the failure by and the call type.
    Failed {
        /// The `error_class` label.
        error_class: &'a str,
        /// The `function_name` label.
        function_name: &'a str,
    },
}

/// One call to a service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceCall<'a> {
    /// The service called.
    pub service: Service,
    /// How long the call took.
    pub duration: Duration,
    /// How it ended.
    pub outcome: ServiceOutcome<'a>,
}

struct Families {
    latency: FamilyId,
    total: FamilyId,
    failed: FamilyId,
}

/// The service families registered in a store, and what each call records in them.
pub struct Services {
    store: Arc<Store>,
    families: Box<[Families]>,
}

impl Services {
    /// Registers every family `PrometheusServicesLogger` declares in `store`.
    pub fn register(store: Arc<Store>) -> Result<Self, FamiliesError> {
        let table: Table = serde_json::from_str(SERVICE_FAMILIES)?;
        register(&store, table.families, false)?;
        let families = |service: Service| -> Result<Families, FamiliesError> {
            let name: &'static str = service.into();
            let id = |kind: &str| {
                let declared = format!("litellm_{name}_{kind}");
                store
                    .family(&declared)
                    .ok_or(FamiliesError::Undeclared(declared))
            };
            Ok(Families {
                latency: id("latency")?,
                total: id("total_requests")?,
                failed: id("failed_requests")?,
            })
        };
        let families = Service::VARIANTS
            .iter()
            .map(|service| families(*service))
            .collect::<Result<_, _>>()?;
        Ok(Self { store, families })
    }

    /// Records `call` in its service's families.
    pub fn record(&self, call: &ServiceCall<'_>) -> Result<(), StoreError> {
        let service: &'static str = call.service.into();
        let families = &self.families[call.service as usize];
        let labels = [service.to_owned()];
        self.store.record(families.total, &labels, Op::Inc(1.0))?;
        match call.outcome {
            ServiceOutcome::Succeeded => self.store.record(
                families.latency,
                &labels,
                Op::Observe(call.duration.as_secs_f64()),
            ),
            ServiceOutcome::Failed {
                error_class,
                function_name,
            } => self.store.record(
                families.failed,
                &[
                    service.to_owned(),
                    error_class.to_owned(),
                    function_name.to_owned(),
                ],
                Op::Inc(1.0),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use super::*;
    use crate::{
        ManualClock,
        exposition::{Scrape, render},
        families::default_store,
        tracker::SeriesLimits,
    };

    #[fixture]
    fn services() -> Services {
        let store = default_store(
            SeriesLimits::default(),
            Box::new(ManualClock::default()),
            None,
            false,
        )
        .unwrap_or_else(|error| panic!("{error}"));
        Services::register(Arc::new(store)).unwrap_or_else(|error| panic!("{error}"))
    }

    fn scrape(services: &Services) -> String {
        render(
            &services.store,
            &Scrape {
                names: Vec::new(),
                is_created_written: false,
            },
        )
    }

    #[rstest]
    fn every_family_python_declares_registers_beside_the_logger_families(services: Services) {
        let table: Table =
            serde_json::from_str(SERVICE_FAMILIES).unwrap_or_else(|error| panic!("{error}"));
        let missing: Vec<&str> = table
            .families
            .iter()
            .map(|family| family.declared.as_str())
            .filter(|declared| services.store.family(declared).is_none())
            .collect();
        assert_eq!(missing, Vec::<&str>::new());
    }

    #[rstest]
    fn each_service_is_one_python_declares(#[values(0, 1, 2, 3, 4)] index: usize) {
        let name: &'static str = Service::VARIANTS[index].into();
        let table: Table =
            serde_json::from_str(SERVICE_FAMILIES).unwrap_or_else(|error| panic!("{error}"));
        assert!(
            table
                .families
                .iter()
                .any(|family| family.declared == format!("litellm_{name}_total_requests"))
        );
    }

    #[rstest]
    #[case::redis(Service::Redis, "redis")]
    #[case::postgres(Service::Postgres, "postgres")]
    fn a_success_counts_a_request_and_observes_its_latency(
        services: Services,
        #[case] service: Service,
        #[case] name: &str,
    ) {
        services
            .record(&ServiceCall {
                service,
                duration: Duration::from_millis(20),
                outcome: ServiceOutcome::Succeeded,
            })
            .unwrap_or_else(|error| panic!("{error}"));
        let text = scrape(&services);
        assert!(text.contains(&format!(
            "# HELP litellm_{name}_total_requests_total Total total_requests for {name} service\n\
             # TYPE litellm_{name}_total_requests_total counter\n\
             litellm_{name}_total_requests_total{{{name}=\"{name}\"}} 1.0\n"
        )));
        assert!(text.contains(&format!(
            "litellm_{name}_latency_bucket{{le=\"0.01\",{name}=\"{name}\"}} 0.0\n\
             litellm_{name}_latency_bucket{{le=\"0.025\",{name}=\"{name}\"}} 1.0\n"
        )));
        assert!(text.contains(&format!(
            "litellm_{name}_latency_count{{{name}=\"{name}\"}} 1.0\n"
        )));
        assert!(!text.contains(&format!("litellm_{name}_failed_requests_total{{")));
    }

    #[rstest]
    #[case::redis(Service::Redis, "redis", "TimeoutError", "GET")]
    #[case::postgres(Service::Postgres, "postgres", "NativeDatabaseError", "find_unique")]
    fn a_failure_counts_a_request_and_a_failure_and_observes_no_latency(
        services: Services,
        #[case] service: Service,
        #[case] name: &str,
        #[case] error_class: &str,
        #[case] function_name: &str,
    ) {
        services
            .record(&ServiceCall {
                service,
                duration: Duration::from_millis(20),
                outcome: ServiceOutcome::Failed {
                    error_class,
                    function_name,
                },
            })
            .unwrap_or_else(|error| panic!("{error}"));
        let text = scrape(&services);
        assert!(text.contains(&format!(
            "litellm_{name}_total_requests_total{{{name}=\"{name}\"}} 1.0\n"
        )));
        assert!(text.contains(&format!(
            "litellm_{name}_failed_requests_total{{error_class=\"{error_class}\",function_name=\"{function_name}\",{name}=\"{name}\"}} 1.0\n"
        )));
        assert!(!text.contains(&format!("litellm_{name}_latency_count{{")));
    }
}
