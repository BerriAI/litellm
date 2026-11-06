//! The [`ServiceMetrics`] families of the registry. Routing health and K8s discovery live here;
//! the other methods record nothing until their family lands (plan Tasks 34 to 37).

use std::time::Duration;

use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_ports::telemetry::{
    AttemptOutcome, DeliveryOutcome, DeploymentLabel, RequestLabels, ServiceMetrics, StatusClass,
    Suppressed,
};
use prometheus::{Counter, CounterVec, GaugeVec, Opts, Registry};

use crate::metrics::MetricsRegistry;

pub(crate) struct ServiceFamilies {
    cooldowns: CounterVec,
    k8s_pods: GaugeVec,
    k8s_dns_errors: Counter,
}

impl ServiceFamilies {
    pub(crate) fn new(registry: &Registry) -> Result<ServiceFamilies, prometheus::Error> {
        let cooldowns = CounterVec::new(
            Opts::new(
                "litellm_deployment_cooldowns_total",
                "Deployment breakers opened, counted once by the instance that opened them.",
            ),
            &["provider"],
        )?;
        let k8s_pods = GaugeVec::new(
            Opts::new(
                "lgw_k8s_pods",
                "Pods the last DNS lookup of a K8s Service deployment found.",
            ),
            &["deployment"],
        )?;
        let k8s_dns_errors = Counter::with_opts(Opts::new(
            "lgw_k8s_dns_errors_total",
            "K8s pod lookups that failed without an authoritative answer.",
        ))?;
        registry.register(Box::new(cooldowns.clone()))?;
        registry.register(Box::new(k8s_pods.clone()))?;
        registry.register(Box::new(k8s_dns_errors.clone()))?;
        Ok(ServiceFamilies {
            cooldowns,
            k8s_pods,
            k8s_dns_errors,
        })
    }
}

impl ServiceMetrics for MetricsRegistry {
    fn integration_delivery(&self, _kind: &'static str, _outcome: DeliveryOutcome) {}

    fn integration_lag(&self, _kind: &'static str, _lag: Duration) {}

    fn integration_dlq(&self, _kind: &'static str) {}

    fn guardrail(
        &self,
        _driver: &'static str,
        _mode: Mode,
        _status: GuardrailStatus,
        _took: Duration,
    ) {
    }

    fn alert_sent(&self, _t: AlertType, _level: Level) {}

    fn alert_suppressed(&self, _t: AlertType, _why: Suppressed) {}

    fn outbox_depth(&self, _depth: u64) {}

    fn deployment_cooldown_opened(&self, provider: &str) {
        self.service.cooldowns.with_label_values(&[provider]).inc();
    }

    fn deployment_attempt(&self, _deployment: &DeploymentLabel, _outcome: AttemptOutcome) {}

    fn fallback_outcome(&self, _ok: bool) {}

    fn k8s_pods(&self, deployment: &str, pods: u32) {
        self.service
            .k8s_pods
            .with_label_values(&[deployment])
            .set(f64::from(pods));
    }

    fn k8s_dns_error(&self) {
        self.service.k8s_dns_errors.inc();
    }

    fn upstream_failure(&self, _l: &RequestLabels, _status_class: StatusClass) {}

    fn latency_per_output_token(&self, _deployment: &DeploymentLabel, _per_token: Duration) {}

    fn zero_cost_request(&self, _provider: &str) {}

    fn ratelimit_rejected(&self, _scope_type: &'static str) {}

    fn dependency_latency(&self, _dependency: &'static str, _took: Duration) {}

    fn overhead_with_guardrails(&self, _l: &RequestLabels, _took: Duration) {}

    fn media_units(&self, _kind: &'static str, _provider: &str, _units: u64) {}

    fn oversize_input(&self, _driver: &'static str) {}

    fn metric_series_folded(&self, _metric: &'static str) {}
}
