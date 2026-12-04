//! The Prometheus registry behind [`Metrics`] (design §8.9, plan P-2). Label values that name an
//! organization-private resource are folded into `org_private` unless the organization is
//! whitelisted, and the `org` label of a non-whitelisted organization is `other`, so label
//! cardinality grows with deployments and not with tenants. Team, key, user, end user and
//! request id are never labels.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use litellm_domain::ids::OrgId;
use litellm_domain::jobs::JobKind;
use litellm_ports::async_jobs::{JobMetrics, PollOutcome};
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::{
    LoopMetrics, LoopName, Metrics, RequestLabels, RequestOutcome, RoutingEvent, ScrapeSource,
    ServiceMetrics, StatusClass, Surface,
};
use prometheus::{
    CounterVec, Encoder, GaugeVec, HistogramOpts, HistogramVec, Opts, Registry, TextEncoder,
};
use rust_decimal::prelude::ToPrimitive;

use crate::mapping::{MappingError, PrometheusConfig, RESERVED_FAMILY_PREFIXES, TenantCounter};
use crate::mcp::McpFamilies;
use crate::platform::PlatformFamilies;
use crate::service::ServiceFamilies;
use crate::sources::{ScrapeSources, exposition};

/// How long a scrape waits for one gauge source unless configured otherwise.
pub const DEFAULT_SCRAPE_TIMEOUT: Duration = Duration::from_secs(2);

const ORG_PRIVATE: &str = "org_private";
const OTHER_ORG: &str = "other";
const GLOBAL_ORG: &str = "global";
const NEGATIVE_COST_WARN_SECS: u64 = 60;

const LATENCY_BUCKETS: [f64; 14] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];

const REQUEST_LABELS: [&str; 6] = [
    "org",
    "model_group",
    "provider",
    "protocol",
    "endpoint_family",
    "status_class",
];
const GROUP_LABELS: [&str; 3] = ["model_group", "provider", "protocol"];
/// The labels of the end-to-end request latency: the group labels and the endpoint family.
const REQUEST_DURATION_LABELS: [&str; 4] = [
    "model_group",
    "provider",
    "protocol",
    "endpoint_family",
];
const POLL_LABELS: [&str; 2] = ["kind", "outcome"];
const POLL_OUTCOMES: [PollOutcome; 4] = [
    PollOutcome::Running,
    PollOutcome::Terminal,
    PollOutcome::NotFound,
    PollOutcome::Error,
];
/// What a label value that is not in its closed set is folded to.
pub const FOLDED_LABEL: &str = "other";

/// `value` when it is one of `allowed`, otherwise [`FOLDED_LABEL`]: nothing a provider, a tenant
/// or a client chooses (a response id, a job id) becomes a label value.
pub fn closed_label<'a>(value: &'a str, allowed: &[&str]) -> &'a str {
    if allowed.contains(&value) {
        value
    } else {
        FOLDED_LABEL
    }
}

pub struct MetricsRegistry {
    registry: Registry,
    org_whitelist: BTreeSet<OrgId>,
    requests: TenantCounter,
    failures: TenantCounter,
    durations: Durations,
    tokens: TenantCounter,
    spend: TenantCounter,
    routing: Routing,
    cache_hits: CounterVec,
    cache_misses: CounterVec,
    bridge_lossy: CounterVec,
    control_rejected: CounterVec,
    sources: ScrapeSources,
    families: Mutex<BTreeMap<&'static str, (&'static [&'static str], CounterVec)>>,
    pub(crate) service: ServiceFamilies,
    pub(crate) platform: PlatformFamilies,
    pub(crate) mcp: McpFamilies,
    job_polls: CounterVec,
    loop_last_success: GaugeVec,
    loop_failures: CounterVec,
    started: Instant,
    last_negative_cost_warning: AtomicU64,
}

struct Durations {
    request: HistogramVec,
    upstream: HistogramVec,
    ttft: HistogramVec,
    overhead: HistogramVec,
}

struct Routing {
    fallbacks: CounterVec,
    affinity_hits: CounterVec,
    affinity_misses: CounterVec,
    provenance_invalid: CounterVec,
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

fn loop_gauge(registry: &Registry) -> Result<GaugeVec, prometheus::Error> {
    let gauge = GaugeVec::new(
        Opts::new(
            "litellm_background_loop_last_success_timestamp_seconds",
            "Unix time of the last successful pass of the per-instance background loops.",
        ),
        &["loop"],
    )?;
    registry.register(Box::new(gauge.clone()))?;
    Ok(gauge)
}

fn histogram(
    registry: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
) -> Result<HistogramVec, prometheus::Error> {
    let histogram = HistogramVec::new(
        HistogramOpts::new(name, help).buckets(LATENCY_BUCKETS.to_vec()),
        labels,
    )?;
    registry.register(Box::new(histogram.clone()))?;
    Ok(histogram)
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
        Protocol::ImageGeneration => "image_generation",
        Protocol::ImageEdit => "image_edit",
        Protocol::ImageVariation => "image_variation",
        Protocol::Transcription => "transcription",
        Protocol::Translation => "translation",
        Protocol::Speech => "speech",
        Protocol::Moderations => "moderations",
        Protocol::Rerank => "rerank",
        Protocol::Ocr => "ocr",
        Protocol::Decisions => "decisions",
        Protocol::Extraction => "extraction",
        Protocol::AssistantsRuns => "assistants_runs",
    }
}

/// The endpoint family a request surface belongs to, named as `EndpointFamily` serializes it
/// (design section 8.9): a closed set, so no tenant or client text becomes a label value. A
/// surface that is no endpoint family of its own (token counting) is folded to [`FOLDED_LABEL`].
pub fn endpoint_family_label(surface: Surface) -> &'static str {
    let Surface::Call(protocol) = surface else {
        return FOLDED_LABEL;
    };
    match protocol {
        Protocol::Chat => "chat",
        Protocol::Messages => "messages",
        Protocol::Responses => "responses",
        Protocol::TextCompletion => "text_completion",
        Protocol::GenerateContent => "generate_content",
        Protocol::Interactions => "interactions",
        Protocol::A2a => "a2a",
        Protocol::Embeddings => "embeddings",
        Protocol::ImageGeneration | Protocol::ImageEdit | Protocol::ImageVariation => "images",
        Protocol::Transcription | Protocol::Translation | Protocol::Speech => "audio",
        Protocol::Moderations => "moderations",
        Protocol::Rerank => "rerank",
        Protocol::Ocr => "ocr",
        Protocol::Decisions => "decisions",
        Protocol::Extraction => "extraction",
        Protocol::AssistantsRuns => "assistant_runs",
    }
}

fn surface_label(surface: Surface) -> &'static str {
    match surface {
        Surface::Call(protocol) => protocol_label(protocol),
        Surface::CountTokens => "count_tokens",
    }
}

impl Durations {
    fn new(registry: &Registry) -> Result<Durations, prometheus::Error> {
        Ok(Durations {
            request: histogram(
                registry,
                "litellm_request_duration_seconds",
                "End-to-end request time.",
                &REQUEST_DURATION_LABELS,
            )?,
            upstream: histogram(
                registry,
                "litellm_upstream_duration_seconds",
                "Time spent in the upstream call of the serving attempt.",
                &GROUP_LABELS,
            )?,
            ttft: histogram(
                registry,
                "litellm_ttft_seconds",
                "Time to the first streamed token.",
                &GROUP_LABELS,
            )?,
            overhead: histogram(
                registry,
                "litellm_gateway_overhead_seconds",
                "Request time outside the upstream call.",
                &GROUP_LABELS,
            )?,
        })
    }
}

impl Routing {
    fn new(registry: &Registry) -> Result<Routing, prometheus::Error> {
        Ok(Routing {
            fallbacks: counter(
                registry,
                "litellm_fallbacks_total",
                "Attempts that moved to another deployment or group.",
                &GROUP_LABELS,
            )?,
            affinity_hits: counter(
                registry,
                "litellm_affinity_hits_total",
                "Routing decisions that followed an affinity.",
                &GROUP_LABELS,
            )?,
            affinity_misses: counter(
                registry,
                "litellm_affinity_misses_total",
                "Routing decisions of an affinity policy that found no affinity.",
                &GROUP_LABELS,
            )?,
            provenance_invalid: counter(
                registry,
                "litellm_continuity_provenance_invalid_total",
                "Continuity state whose provenance did not verify.",
                &GROUP_LABELS,
            )?,
        })
    }

    fn of(&self, event: RoutingEvent) -> &CounterVec {
        match event {
            RoutingEvent::Fallback => &self.fallbacks,
            RoutingEvent::AffinityHit => &self.affinity_hits,
            RoutingEvent::AffinityMiss => &self.affinity_misses,
            RoutingEvent::ProvenanceInvalid => &self.provenance_invalid,
        }
    }
}

impl MetricsRegistry {
    pub fn new(org_whitelist: BTreeSet<OrgId>) -> Result<MetricsRegistry, prometheus::Error> {
        MetricsRegistry::with_prometheus(org_whitelist, &PrometheusConfig::default())
    }

    /// The registry with the tenant labels and series cap of `telemetry.prometheus`.
    pub fn with_prometheus(
        org_whitelist: BTreeSet<OrgId>,
        config: &PrometheusConfig,
    ) -> Result<MetricsRegistry, prometheus::Error> {
        let registry = Registry::new();
        Ok(MetricsRegistry {
            requests: TenantCounter::new(
                &registry,
                "litellm_requests_total",
                "Requests by outcome class.",
                &REQUEST_LABELS,
                config,
            )?,
            failures: TenantCounter::new(
                &registry,
                "litellm_request_failures_total",
                "Requests that ended in an error status.",
                &REQUEST_LABELS,
                config,
            )?,
            durations: Durations::new(&registry)?,
            tokens: TenantCounter::new(
                &registry,
                "litellm_tokens_total",
                "Tokens of served requests.",
                &["model_group", "provider", "protocol", "direction"],
                config,
            )?,
            spend: TenantCounter::new(
                &registry,
                "litellm_spend_total",
                "Cost of served requests.",
                &GROUP_LABELS,
                config,
            )?,
            routing: Routing::new(&registry)?,
            cache_hits: counter(
                &registry,
                "litellm_cache_hits_total",
                "Response cache lookups that hit.",
                &GROUP_LABELS,
            )?,
            cache_misses: counter(
                &registry,
                "litellm_cache_misses_total",
                "Response cache lookups that missed.",
                &GROUP_LABELS,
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
            sources: ScrapeSources::new(&registry, DEFAULT_SCRAPE_TIMEOUT)?,
            families: Mutex::new(BTreeMap::new()),
            service: ServiceFamilies::new(&registry)?,
            platform: PlatformFamilies::new(&registry)?,
            mcp: McpFamilies::new(&registry)?,
            job_polls: counter(
                &registry,
                "litellm_async_job_poll_total",
                "Polls of asynchronous provider jobs by kind and outcome.",
                &POLL_LABELS,
            )?,
            loop_last_success: loop_gauge(&registry)?,
            loop_failures: counter(
                &registry,
                "litellm_background_loop_failures_total",
                "Failed passes of the per-instance background loops.",
                &["loop"],
            )?,
            registry,
            org_whitelist,
            started: Instant::now(),
            last_negative_cost_warning: AtomicU64::new(0),
        })
    }

    /// How long a scrape waits for one gauge source (`telemetry.metrics.scrape_timeout`).
    pub fn with_scrape_timeout(mut self, timeout: Duration) -> MetricsRegistry {
        self.sources.set_timeout(timeout);
        self
    }

    /// Adds a gauge source that is read on every scrape. `name` is a closed identifier of the
    /// source (it is the `source` label of the timeout counter).
    pub fn register_source(&self, name: &'static str, source: Arc<dyn ScrapeSource>) {
        self.sources.register(name, source);
    }

    /// One scrape: the registry followed by the gauges of every source that answered in time.
    pub async fn scrape(&self) -> String {
        let gauges = self.sources.collect().await;
        let mut text = self.render();
        text.push_str(&exposition(&gauges));
        text
    }

    /// The registry alone in the Prometheus text exposition format.
    pub fn render(&self) -> String {
        let mut buffer = Vec::new();
        if let Err(error) = TextEncoder::new().encode(&self.registry.gather(), &mut buffer) {
            tracing::error!(%error, "metrics_encode_failed");
        }
        String::from_utf8(buffer).unwrap_or_default()
    }

    fn listed(&self, l: &RequestLabels) -> bool {
        self.listed_org(l.org)
    }

    /// Whether the resources of `org` keep their own label values (`None`: a global resource).
    pub(crate) fn listed_org(&self, org: Option<OrgId>) -> bool {
        org.is_none_or(|org| self.org_whitelist.contains(&org))
    }

    /// The counter family `name` of a phase whose emitter lives elsewhere (MCP, managed files and
    /// batches). Asking again for the same name and labels returns the same counter, so two
    /// emitters never create the family twice.
    pub fn register_family(
        &self,
        name: &'static str,
        help: &str,
        labels: &'static [&'static str],
    ) -> Result<CounterVec, MappingError> {
        if !RESERVED_FAMILY_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
        {
            return Err(MappingError::NotReserved(name.to_owned()));
        }
        let mut families = self.families.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((known, counter)) = families.get(name) {
            return if *known == labels {
                Ok(counter.clone())
            } else {
                Err(MappingError::FamilyLabelMismatch(name.to_owned()))
            };
        }
        let counter = CounterVec::new(Opts::new(name, help), labels)
            .map_err(|error| MappingError::Registry(error.to_string()))?;
        self.registry
            .register(Box::new(counter.clone()))
            .map_err(|error| MappingError::Registry(error.to_string()))?;
        families.insert(name, (labels, counter.clone()));
        Ok(counter)
    }

    fn group_labels<'a>(&self, l: &'a RequestLabels) -> [&'a str; 3] {
        let (group, provider) = if self.listed(l) {
            (l.model_group.as_str(), l.provider.as_str())
        } else {
            (ORG_PRIVATE, ORG_PRIVATE)
        };
        [group, provider, surface_label(l.surface)]
    }

    /// Counts the tokens and spend of served work, and returns the metrics whose series folded.
    fn served(&self, l: &RequestLabels, outcome: &RequestOutcome) -> Vec<Option<&'static str>> {
        let [group, provider, surface] = self.group_labels(l);
        let listed = l
            .tenant
            .org
            .filter(|caller| self.org_whitelist.contains(caller));
        let series = [group, provider, surface];
        let mut folded = Vec::new();
        let directions = [("input", outcome.tokens_in), ("output", outcome.tokens_out)]
            .into_iter()
            .chain(
                outcome
                    .extra_tokens
                    .labelled()
                    .into_iter()
                    .filter(|(_, tokens)| *tokens > 0),
            );
        for (direction, tokens) in directions {
            folded.push(
                self.tokens
                    .add(
                        &[group, provider, surface, direction],
                        &l.tenant,
                        listed,
                        tokens.to_f64().unwrap_or(0.0),
                    )
                    .then_some("litellm_tokens_total"),
            );
        }
        let cost = outcome.cost.to_f64().unwrap_or(0.0);
        if cost < 0.0 {
            self.warn_negative_cost();
        }
        folded.push(
            self.spend
                .add(&series, &l.tenant, listed, cost.max(0.0))
                .then_some("litellm_spend_total"),
        );
        folded
    }

    fn org_label(&self, l: &RequestLabels) -> String {
        match l.org {
            None => GLOBAL_ORG.to_owned(),
            Some(org) if self.org_whitelist.contains(&org) => org.to_string(),
            Some(_) => OTHER_ORG.to_owned(),
        }
    }

    /// A negative cost cannot lower a counter; say so at most once a minute, without labels.
    fn warn_negative_cost(&self) {
        let now = self.started.elapsed().as_secs().saturating_add(1);
        let last = self.last_negative_cost_warning.load(Ordering::Relaxed);
        let due = last == 0 || now.saturating_sub(last) >= NEGATIVE_COST_WARN_SECS;
        if due
            && self
                .last_negative_cost_warning
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            tracing::warn!(event = "metrics_negative_cost_clamped");
        }
    }

    fn observe(histogram: &HistogramVec, labels: &[&str], seconds: Duration) {
        histogram
            .with_label_values(labels)
            .observe(seconds.as_secs_f64());
    }
}

impl LoopMetrics for MetricsRegistry {
    fn success(&self, name: LoopName, at: jiff::Timestamp) {
        let seconds = at.as_millisecond() as f64 / 1000.0;
        self.loop_last_success
            .with_label_values(&[name.label()])
            .set(seconds);
    }

    fn failure(&self, name: LoopName) {
        self.loop_failures.with_label_values(&[name.label()]).inc();
    }
}

impl JobMetrics for MetricsRegistry {
    fn poll(&self, kind: JobKind, outcome: PollOutcome) {
        let kinds: Vec<&str> = JobKind::ALL.iter().map(|kind| kind.name()).collect();
        let outcomes: Vec<&str> = POLL_OUTCOMES.iter().map(|o| o.label()).collect();
        self.job_polls
            .with_label_values(&[
                closed_label(kind.name(), &kinds),
                closed_label(outcome.label(), &outcomes),
            ])
            .inc();
    }
}

impl Metrics for MetricsRegistry {
    fn request(&self, l: &RequestLabels, outcome: &RequestOutcome) {
        let [group, provider, surface] = self.group_labels(l);
        let family = endpoint_family_label(l.surface);
        let org = self.org_label(l);
        let listed = l
            .tenant
            .org
            .filter(|caller| self.org_whitelist.contains(caller));
        let labels = [
            org.as_str(),
            group,
            provider,
            surface,
            family,
            outcome.status_class.label(),
        ];
        let mut folded = vec![
            self.requests
                .add(&labels, &l.tenant, listed, 1.0)
                .then_some("litellm_requests_total"),
        ];
        if matches!(
            outcome.status_class,
            StatusClass::ClientError | StatusClass::ServerError
        ) {
            folded.push(
                self.failures
                    .add(&labels, &l.tenant, listed, 1.0)
                    .then_some("litellm_request_failures_total"),
            );
        }
        let series = [group, provider, surface];
        Self::observe(
            &self.durations.request,
            &[group, provider, surface, family],
            outcome.e2e,
        );
        Self::observe(&self.durations.overhead, &series, outcome.overhead);
        if let Some(upstream) = outcome.upstream {
            Self::observe(&self.durations.upstream, &series, upstream);
        }
        if let Some(ttft) = outcome.ttft {
            Self::observe(&self.durations.ttft, &series, ttft);
        }
        folded.extend(self.served(l, outcome));
        folded
            .into_iter()
            .flatten()
            .for_each(|metric| self.metric_series_folded(metric));
    }

    fn loop_round(&self, l: &RequestLabels, outcome: &RequestOutcome) {
        self.served(l, outcome)
            .into_iter()
            .flatten()
            .for_each(|metric| self.metric_series_folded(metric));
    }

    fn routing(&self, l: &RequestLabels, ev: RoutingEvent) {
        self.routing
            .of(ev)
            .with_label_values(&self.group_labels(l))
            .inc();
    }

    fn bridge_lossy(&self, bridge: &str, field: &str) {
        self.bridge_lossy.with_label_values(&[bridge, field]).inc();
    }

    fn control_rejected(&self, control: &str) {
        self.control_rejected.with_label_values(&[control]).inc();
    }

    fn cache(&self, l: &RequestLabels, hit: bool) {
        let counter = if hit {
            &self.cache_hits
        } else {
            &self.cache_misses
        };
        counter.with_label_values(&self.group_labels(l)).inc();
    }
}
