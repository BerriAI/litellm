//! The Prometheus registry behind [`Metrics`] (design §8.9, plan P-2). Label values that name an
//! organization-private resource are folded into `org_private` unless the organization is
//! whitelisted, so label cardinality does not grow with tenants.

use std::collections::BTreeSet;

use litellm_domain::ids::OrgId;
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::{Metrics, RequestLabels, RequestOutcome, RoutingEvent, StatusClass};
use prometheus::{CounterVec, Encoder, Opts, Registry, TextEncoder};

const ORG_PRIVATE: &str = "org_private";

pub struct MetricsRegistry {
    registry: Registry,
    org_whitelist: BTreeSet<OrgId>,
    requests: CounterVec,
    failures: CounterVec,
    routing: CounterVec,
    bridge_lossy: CounterVec,
    control_rejected: CounterVec,
    cache: CounterVec,
}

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

fn protocol_label(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::Chat => "chat",
        Protocol::Messages => "messages",
        Protocol::Responses => "responses",
        Protocol::TextCompletion => "text_completion",
        Protocol::GenerateContent => "generate_content",
        Protocol::Interactions => "interactions",
        Protocol::A2a => "a2a",
        Protocol::Embeddings => "embeddings",
    }
}

fn event_label(event: RoutingEvent) -> &'static str {
    match event {
        RoutingEvent::Fallback => "fallback",
        RoutingEvent::CooldownOpened => "cooldown_opened",
        RoutingEvent::AffinityHit => "affinity_hit",
        RoutingEvent::AffinityMiss => "affinity_miss",
        RoutingEvent::ProvenanceInvalid => "provenance_invalid",
    }
}

impl MetricsRegistry {
    pub fn new(org_whitelist: BTreeSet<OrgId>) -> Result<MetricsRegistry, prometheus::Error> {
        let registry = Registry::new();
        let request_labels = ["model_group", "provider", "protocol", "status_class"];
        Ok(MetricsRegistry {
            requests: counter(
                &registry,
                "litellm_requests_total",
                "Requests by outcome class.",
                &request_labels,
            )?,
            failures: counter(
                &registry,
                "litellm_request_failures_total",
                "Requests that ended in an error status.",
                &request_labels,
            )?,
            routing: counter(
                &registry,
                "litellm_routing_events_total",
                "Routing events.",
                &["model_group", "provider", "protocol", "event"],
            )?,
            bridge_lossy: counter(
                &registry,
                "litellm_bridge_lossy_total",
                "Fields a protocol bridge could not carry.",
                &["bridge", "field"],
            )?,
            control_rejected: counter(
                &registry,
                "litellm_request_control_rejected_total",
                "Request controls refused.",
                &["control"],
            )?,
            cache: counter(
                &registry,
                "litellm_cache_requests_total",
                "Response cache lookups.",
                &["model_group", "provider", "protocol", "result"],
            )?,
            registry,
            org_whitelist,
        })
    }

    /// The registry in the Prometheus text exposition format.
    pub fn render(&self) -> String {
        let mut buffer = Vec::new();
        if let Err(error) = TextEncoder::new().encode(&self.registry.gather(), &mut buffer) {
            tracing::error!(%error, "metrics_encode_failed");
        }
        String::from_utf8(buffer).unwrap_or_default()
    }

    fn folded<'a>(&self, l: &'a RequestLabels) -> (&'a str, &'a str) {
        let whitelisted = l.org.is_none_or(|org| self.org_whitelist.contains(&org));
        if whitelisted {
            (l.model_group.as_str(), l.provider.as_str())
        } else {
            (ORG_PRIVATE, ORG_PRIVATE)
        }
    }
}

impl Metrics for MetricsRegistry {
    fn request(&self, l: &RequestLabels, outcome: &RequestOutcome) {
        let (group, provider) = self.folded(l);
        let labels = [
            group,
            provider,
            protocol_label(l.protocol),
            outcome.status_class.label(),
        ];
        self.requests.with_label_values(&labels).inc();
        if outcome.status_class != StatusClass::Success {
            self.failures.with_label_values(&labels).inc();
        }
    }

    fn routing(&self, l: &RequestLabels, ev: RoutingEvent) {
        let (group, provider) = self.folded(l);
        self.routing
            .with_label_values(&[group, provider, protocol_label(l.protocol), event_label(ev)])
            .inc();
    }

    fn bridge_lossy(&self, bridge: &str, field: &str) {
        self.bridge_lossy.with_label_values(&[bridge, field]).inc();
    }

    fn control_rejected(&self, control: &str) {
        self.control_rejected.with_label_values(&[control]).inc();
    }

    fn cache(&self, l: &RequestLabels, hit: bool) {
        let (group, provider) = self.folded(l);
        let result = if hit { "hit" } else { "miss" };
        self.cache
            .with_label_values(&[group, provider, protocol_label(l.protocol), result])
            .inc();
    }
}
