//! The [`ServiceMetrics`] families of the registry: routing health and K8s discovery, the
//! per-deployment counters, the guardrail and integration families and the dependency latency.
//! The alert and oversize-input methods record nothing until their family lands.

use std::time::Duration;

use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_ports::telemetry::{
    AttemptOutcome, DeliveryOutcome, DeploymentLabel, MEDIA_IMAGES_GENERATED, MEDIA_VIDEO_SECONDS,
    PolicyResolutionOutcome, RequestLabels, ServiceMetrics, ShapeLabel, StatusClass,
    SubCallOutcome, Suppressed,
};
use prometheus::{Counter, CounterVec, GaugeVec, HistogramOpts, HistogramVec, Opts, Registry};
use rust_decimal::prelude::ToPrimitive;

use crate::metrics::MetricsRegistry;

const ORG_PRIVATE: &str = "org_private";
const DEPLOYMENT_LABELS: [&str; 3] = ["deployment", "model_group", "provider"];
const GROUP_PROVIDER_LABELS: [&str; 2] = ["model_group", "provider"];
const UPSTREAM_FAILURE_LABELS: [&str; 3] = ["provider", "model_group", "status_class"];
const GUARDRAIL_LABELS: [&str; 3] = ["guardrail_name", "mode", "status"];

const LATENCY_BUCKETS: [f64; 14] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];
const PER_TOKEN_BUCKETS: [f64; 11] = [
    0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0,
];
const DEPENDENCY_BUCKETS: [f64; 12] = [
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
];

fn counter(
    registry: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
) -> Result<CounterVec, prometheus::Error> {
    let counter = CounterVec::new(Opts::new(name, help), labels)?;
    registry.register(Box::new(counter.clone()))?;
    Ok(counter)
}

pub(crate) fn plain_counter(
    registry: &Registry,
    name: &str,
    help: &str,
) -> Result<Counter, prometheus::Error> {
    let counter = Counter::with_opts(Opts::new(name, help))?;
    registry.register(Box::new(counter.clone()))?;
    Ok(counter)
}

fn histogram(
    registry: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
    buckets: &[f64],
) -> Result<HistogramVec, prometheus::Error> {
    let histogram = HistogramVec::new(
        HistogramOpts::new(name, help).buckets(buckets.to_vec()),
        labels,
    )?;
    registry.register(Box::new(histogram.clone()))?;
    Ok(histogram)
}

fn gauge(
    registry: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
) -> Result<GaugeVec, prometheus::Error> {
    let gauge = GaugeVec::new(Opts::new(name, help), labels)?;
    registry.register(Box::new(gauge.clone()))?;
    Ok(gauge)
}

struct DeploymentFamilies {
    successes: CounterVec,
    failures: CounterVec,
    total: CounterVec,
    per_output_token: HistogramVec,
    successful_fallbacks: Counter,
    failed_fallbacks: Counter,
}

impl DeploymentFamilies {
    fn new(registry: &Registry) -> Result<DeploymentFamilies, prometheus::Error> {
        Ok(DeploymentFamilies {
            successes: counter(
                registry,
                "litellm_deployment_success_responses_total",
                "Attempts on a deployment that succeeded.",
                &DEPLOYMENT_LABELS,
            )?,
            failures: counter(
                registry,
                "litellm_deployment_failure_responses_total",
                "Attempts on a deployment that failed.",
                &DEPLOYMENT_LABELS,
            )?,
            total: counter(
                registry,
                "litellm_deployment_total_requests_total",
                "Attempts on a deployment.",
                &DEPLOYMENT_LABELS,
            )?,
            per_output_token: histogram(
                registry,
                "litellm_deployment_latency_per_output_token_seconds",
                "Upstream time per output token of a served call.",
                &DEPLOYMENT_LABELS,
                &PER_TOKEN_BUCKETS,
            )?,
            successful_fallbacks: plain_counter(
                registry,
                "litellm_deployment_successful_fallbacks_total",
                "Calls served by a fallback group.",
            )?,
            failed_fallbacks: plain_counter(
                registry,
                "litellm_deployment_failed_fallbacks_total",
                "Calls that ended in error after trying a fallback group.",
            )?,
        })
    }
}

struct GuardrailFamilies {
    requests: CounterVec,
    errors: CounterVec,
    latency: HistogramVec,
}

struct IntegrationFamilies {
    delivery_failures: CounterVec,
    lag: GaugeVec,
    dlq: CounterVec,
    deferred: CounterVec,
}

pub(crate) struct ServiceFamilies {
    cooldowns: CounterVec,
    k8s_pods: GaugeVec,
    spend_capture_rate: GaugeVec,
    k8s_dns_errors: Counter,
    deployments: DeploymentFamilies,
    guardrails: GuardrailFamilies,
    integrations: IntegrationFamilies,
    upstream_failures: CounterVec,
    zero_cost: CounterVec,
    ratelimit_rejections: CounterVec,
    dependency_latency: HistogramVec,
    overhead_with_guardrails: HistogramVec,
    images_generated: CounterVec,
    video_seconds: CounterVec,
    series_folded: CounterVec,
    session_summary_write_failures: Counter,
    request_log_dropped: CounterVec,
    request_log_written: Counter,
    request_log_stream_body_over_bound: Counter,
    subcalls: CounterVec,
    policy_resolutions: CounterVec,
    smart_routes: CounterVec,
}

impl ServiceFamilies {
    pub(crate) fn new(registry: &Registry) -> Result<ServiceFamilies, prometheus::Error> {
        Ok(ServiceFamilies {
            cooldowns: counter(
                registry,
                "litellm_deployment_cooldowns_total",
                "Deployment breakers opened, counted once by the instance that opened them.",
                &["provider"],
            )?,
            k8s_pods: gauge(
                registry,
                "lgw_k8s_pods",
                "Pods the last DNS lookup of a K8s Service deployment found.",
                &["deployment"],
            )?,
            spend_capture_rate: gauge(
                registry,
                "litellm_spend_capture_rate",
                "Spend the gateway captured as a share of the provider bill on the last checked day.",
                &["provider"],
            )?,
            k8s_dns_errors: plain_counter(
                registry,
                "lgw_k8s_dns_errors_total",
                "K8s pod lookups that failed without an authoritative answer.",
            )?,
            deployments: DeploymentFamilies::new(registry)?,
            guardrails: GuardrailFamilies {
                requests: counter(
                    registry,
                    "litellm_guardrail_requests_total",
                    "Guardrail checks by driver, mode and status.",
                    &GUARDRAIL_LABELS,
                )?,
                errors: counter(
                    registry,
                    "litellm_guardrail_errors_total",
                    "Guardrail checks that failed open or closed.",
                    &GUARDRAIL_LABELS,
                )?,
                latency: histogram(
                    registry,
                    "litellm_guardrail_latency_seconds",
                    "Time of a guardrail check.",
                    &GUARDRAIL_LABELS,
                    &LATENCY_BUCKETS,
                )?,
            },
            integrations: IntegrationFamilies {
                delivery_failures: counter(
                    registry,
                    "litellm_integration_delivery_failures_total",
                    "Deliveries to an integration destination that did not succeed.",
                    &["integration_kind"],
                )?,
                lag: gauge(
                    registry,
                    "litellm_integration_lag_seconds",
                    "Age of the oldest undelivered event of an integration kind.",
                    &["integration_kind"],
                )?,
                dlq: counter(
                    registry,
                    "litellm_integration_dlq_total",
                    "Events moved to the dead-letter queue.",
                    &["integration_kind"],
                )?,
                deferred: counter(
                    registry,
                    "litellm_license_deferred_events",
                    "Events an unlicensed integration gave up on after the deferral limits.",
                    &["integration"],
                )?,
            },
            upstream_failures: counter(
                registry,
                "litellm_upstream_failures_total",
                "Upstream attempts that failed.",
                &UPSTREAM_FAILURE_LABELS,
            )?,
            zero_cost: counter(
                registry,
                "litellm_zero_cost_requests_total",
                "Served calls that settled at zero cost, cache hits excluded.",
                &["provider"],
            )?,
            ratelimit_rejections: counter(
                registry,
                "litellm_ratelimit_rejections_total",
                "Calls the rate limiter refused, by refusing scope kind and admission shape.",
                &["scope_type", "shape"],
            )?,
            dependency_latency: histogram(
                registry,
                "litellm_dependency_latency_seconds",
                "Round trip to a dependency.",
                &["dependency"],
                &DEPENDENCY_BUCKETS,
            )?,
            overhead_with_guardrails: histogram(
                registry,
                "litellm_overhead_with_guardrails_seconds",
                "Time the guardrails of a call took.",
                &GROUP_PROVIDER_LABELS,
                &LATENCY_BUCKETS,
            )?,
            images_generated: counter(
                registry,
                "litellm_images_generated_total",
                "Images generated by served calls.",
                &["provider"],
            )?,
            video_seconds: counter(
                registry,
                "litellm_video_duration_seconds_total",
                "Seconds of video generated by served calls.",
                &["provider"],
            )?,
            series_folded: counter(
                registry,
                "litellm_metric_series_folded_total",
                "Label sets counted under other because the series cap of a metric was reached.",
                &["metric"],
            )?,
            session_summary_write_failures: plain_counter(
                registry,
                "litellm_session_summary_write_failures_total",
                "Session summary writes that failed or were dropped; the request itself was served.",
            )?,
            request_log_dropped: counter(
                registry,
                "litellm_request_log_dropped_total",
                "Request log records dropped, by reason (queue_full, write_failed, shutdown).",
                &["reason"],
            )?,
            request_log_written: plain_counter(
                registry,
                "litellm_request_log_written_total",
                "Request log detail rows the writer stored.",
            )?,
            request_log_stream_body_over_bound: plain_counter(
                registry,
                "litellm_request_log_stream_body_over_bound_total",
                "Streamed response bodies not kept by the request log because they outgrew the body bound.",
            )?,
            subcalls: counter(
                registry,
                "litellm_subcall_total",
                "Booked subcalls by the origin of their usage and how they ended.",
                &["origin", "outcome"],
            )?,
            policy_resolutions: counter(
                registry,
                "litellm_policy_resolution_total",
                "Collections of the policies of a request by outcome.",
                &["outcome"],
            )?,
            smart_routes: counter(
                registry,
                "litellm_smart_route_total",
                "Smart router decisions by router type and cause.",
                &["router_type", "cause"],
            )?,
        })
    }
}

impl MetricsRegistry {
    /// The `deployment`, `model_group` and `provider` values of a deployment series: an
    /// organization's private deployment is one `org_private` series unless it is whitelisted.
    fn deployment_labels<'a>(&self, d: &'a DeploymentLabel) -> [&'a str; 3] {
        if self.listed_org(d.org) {
            [&d.deployment, &d.model_group, &d.provider]
        } else {
            [ORG_PRIVATE; 3]
        }
    }

    fn group_provider<'a>(&self, l: &'a RequestLabels) -> [&'a str; 2] {
        if self.listed_org(l.org) {
            [&l.model_group, &l.provider]
        } else {
            [ORG_PRIVATE; 2]
        }
    }
}

fn guardrail_errored(status: GuardrailStatus) -> bool {
    matches!(
        status,
        GuardrailStatus::FailedOpen | GuardrailStatus::FailedClosed
    )
}

impl ServiceMetrics for MetricsRegistry {
    fn integration_delivery(&self, kind: &'static str, outcome: DeliveryOutcome) {
        if outcome != DeliveryOutcome::Delivered {
            self.service
                .integrations
                .delivery_failures
                .with_label_values(&[kind])
                .inc();
        }
    }

    fn integration_lag(&self, kind: &'static str, lag: Duration) {
        self.service
            .integrations
            .lag
            .with_label_values(&[kind])
            .set(lag.as_secs_f64());
    }

    fn integration_dlq(&self, kind: &'static str) {
        self.service
            .integrations
            .dlq
            .with_label_values(&[kind])
            .inc();
    }

    fn license_deferred_events(&self, kind: &'static str, evicted: u64) {
        self.service
            .integrations
            .deferred
            .with_label_values(&[kind])
            .inc_by(evicted.to_f64().unwrap_or(0.0));
    }

    fn guardrail(&self, driver: &'static str, mode: Mode, status: GuardrailStatus, took: Duration) {
        let labels = [driver, mode.name(), status.as_str()];
        let families = &self.service.guardrails;
        families.requests.with_label_values(&labels).inc();
        if guardrail_errored(status) {
            families.errors.with_label_values(&labels).inc();
        }
        families
            .latency
            .with_label_values(&labels)
            .observe(took.as_secs_f64());
    }

    fn alert_sent(&self, _t: AlertType, _level: Level) {}

    fn alert_suppressed(&self, _t: AlertType, _why: Suppressed) {}

    fn outbox_depth(&self, depth: u64) {
        self.platform.set_outbox_depth(depth);
    }

    fn deployment_cooldown_opened(&self, provider: &str) {
        self.service.cooldowns.with_label_values(&[provider]).inc();
    }

    fn deployment_attempt(&self, deployment: &DeploymentLabel, outcome: AttemptOutcome) {
        let labels = self.deployment_labels(deployment);
        let families = &self.service.deployments;
        families.total.with_label_values(&labels).inc();
        match outcome {
            AttemptOutcome::Success => families.successes.with_label_values(&labels).inc(),
            AttemptOutcome::Failure => families.failures.with_label_values(&labels).inc(),
        }
    }

    fn fallback_outcome(&self, ok: bool) {
        let families = &self.service.deployments;
        if ok {
            families.successful_fallbacks.inc();
        } else {
            families.failed_fallbacks.inc();
        }
    }

    fn k8s_pods(&self, deployment: &str, pods: u32) {
        self.service
            .k8s_pods
            .with_label_values(&[deployment])
            .set(f64::from(pods));
    }

    fn spend_capture_rate(&self, provider: &str, ratio: Option<f64>) {
        match ratio {
            Some(ratio) => self
                .service
                .spend_capture_rate
                .with_label_values(&[provider])
                .set(ratio),
            None => {
                if let Err(error) = self
                    .service
                    .spend_capture_rate
                    .remove_label_values(&[provider])
                {
                    tracing::debug!(%error, provider, "capture rate series was not present");
                }
            }
        }
    }

    fn k8s_dns_error(&self) {
        self.service.k8s_dns_errors.inc();
    }

    fn upstream_failure(&self, l: &RequestLabels, status_class: StatusClass) {
        let [group, provider] = self.group_provider(l);
        self.service
            .upstream_failures
            .with_label_values(&[provider, group, status_class.label()])
            .inc();
    }

    fn latency_per_output_token(&self, deployment: &DeploymentLabel, per_token: Duration) {
        self.service
            .deployments
            .per_output_token
            .with_label_values(&self.deployment_labels(deployment))
            .observe(per_token.as_secs_f64());
    }

    fn zero_cost_request(&self, deployment: &DeploymentLabel) {
        let [_, _, provider] = self.deployment_labels(deployment);
        self.service.zero_cost.with_label_values(&[provider]).inc();
    }

    fn ratelimit_rejected(&self, scope_type: &'static str, shape: ShapeLabel) {
        self.service
            .ratelimit_rejections
            .with_label_values(&[scope_type, shape.label()])
            .inc();
    }

    fn dependency_latency(&self, dependency: &'static str, took: Duration) {
        self.service
            .dependency_latency
            .with_label_values(&[dependency])
            .observe(took.as_secs_f64());
    }

    fn overhead_with_guardrails(&self, l: &RequestLabels, took: Duration) {
        self.service
            .overhead_with_guardrails
            .with_label_values(&self.group_provider(l))
            .observe(took.as_secs_f64());
    }

    fn media_units(&self, kind: &'static str, deployment: &DeploymentLabel, units: u64) {
        let [_, _, provider] = self.deployment_labels(deployment);
        let family = match kind {
            MEDIA_IMAGES_GENERATED => &self.service.images_generated,
            MEDIA_VIDEO_SECONDS => &self.service.video_seconds,
            _ => return,
        };
        family
            .with_label_values(&[provider])
            .inc_by(units.to_f64().unwrap_or(0.0));
    }

    fn oversize_input(&self, _driver: &'static str) {}

    fn metric_series_folded(&self, metric: &'static str) {
        self.service
            .series_folded
            .with_label_values(&[metric])
            .inc();
    }

    fn session_summary_write_failed(&self) {
        self.service.session_summary_write_failures.inc();
    }

    fn request_log_dropped(&self, reason: &'static str, records: u64) {
        self.service
            .request_log_dropped
            .with_label_values(&[reason])
            .inc_by(records as f64);
    }

    fn request_log_dropped_total(&self) -> u64 {
        litellm_ports::request_log::DropReason::ALL
            .iter()
            .map(|reason| {
                self.service
                    .request_log_dropped
                    .with_label_values(&[reason.name()])
                    .get()
            })
            .sum::<f64>()
            .to_u64()
            .unwrap_or(0)
    }

    fn request_log_written(&self, rows: u64) {
        self.service.request_log_written.inc_by(rows as f64);
    }

    fn request_log_stream_body_over_bound(&self) {
        self.service.request_log_stream_body_over_bound.inc();
    }

    fn subcall(&self, origin: UsageOrigin, outcome: SubCallOutcome) {
        self.service
            .subcalls
            .with_label_values(&[origin.name(), outcome.name()])
            .inc();
    }

    fn policy_resolution(&self, outcome: PolicyResolutionOutcome) {
        self.service
            .policy_resolutions
            .with_label_values(&[outcome.name()])
            .inc();
    }

    fn smart_route(&self, router_type: &'static str, cause: &'static str) {
        self.service
            .smart_routes
            .with_label_values(&[router_type, cause])
            .inc();
    }
}
