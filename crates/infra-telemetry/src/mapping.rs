//! The legacy Prometheus name mapping (design §8.19.7): which old metrics have no counterpart by
//! design, which families belong to other phases, and the bounded tenant labels
//! (`telemetry.prometheus`). Tenant labels are off by default. When on, a request counter carries
//! them, at most `max_series_per_metric` distinct label sets get their own series, and any later
//! set is counted under `other` so that a flood of new team, key or tag values cannot grow the
//! registry without bound.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Mutex, PoisonError};

use litellm_domain::ids::OrgId;
use litellm_ports::telemetry::TenantDims;
use prometheus::{CounterVec, Opts, Registry};

/// The request counters that carry tenant labels.
pub const TENANT_METRICS: [&str; 4] = [
    "litellm_requests_total",
    "litellm_request_failures_total",
    "litellm_tokens_total",
    "litellm_spend_total",
];

/// Legacy metrics the gateway does not export, as written in the disposition table of the plan
/// (Task 34). One `*` stands for any text.
pub const ABSENT_BY_DESIGN: [&str; 11] = [
    "litellm_request_queue_time_seconds",
    "litellm_remaining_*_budget_metric",
    "*_max_budget_metric",
    "*_budget_remaining_hours_metric",
    "litellm_provider_remaining_budget_metric",
    "litellm_remaining_requests_metric",
    "litellm_remaining_tokens_metric",
    "*_rate_limit_allowed_metric",
    "*_rate_limit_used_metric",
    "litellm_redis_circuit_breaker_*",
    "*_spend_update_queue_size",
];

/// What a family registered through `MetricsRegistry::register_family` may be called: the
/// families whose emitters live in the managed resource and MCP phases.
pub const RESERVED_FAMILY_PREFIXES: [&str; 4] = [
    "litellm_mcp_",
    "litellm_managed_file_",
    "litellm_managed_batch_",
    "litellm_check_batch_cost_",
];

const OTHER: &str = "other";
const ORG_PRIVATE: &str = "org_private";
const NONE: &str = "none";
const MAX_LABEL_CHARS: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MappingError {
    #[error("{0} is not a tenant label (team, key_alias, user, end_user, tag)")]
    UnknownTenantLabel(String),
    #[error("request_id is never a metric label")]
    RequestIdLabel,
    #[error("max_series_per_metric must be at least 1")]
    ZeroSeriesCap,
    #[error("{0} is not a request counter with tenant labels")]
    UnknownMetric(String),
    #[error("{label} is not in tenant_labels, so {metric} cannot use it")]
    WidenedLabels { metric: String, label: String },
    #[error("{0} is not a reserved family name")]
    NotReserved(String),
    #[error("{0} is already registered with other labels")]
    FamilyLabelMismatch(String),
    #[error("registering the family failed: {0}")]
    Registry(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TenantLabel {
    Team,
    KeyAlias,
    User,
    EndUser,
    Tag,
}

impl TenantLabel {
    pub fn name(self) -> &'static str {
        match self {
            TenantLabel::Team => "team",
            TenantLabel::KeyAlias => "key_alias",
            TenantLabel::User => "user",
            TenantLabel::EndUser => "end_user",
            TenantLabel::Tag => "tag",
        }
    }

    pub fn parse(raw: &str) -> Result<TenantLabel, MappingError> {
        match raw {
            "team" => Ok(TenantLabel::Team),
            "key_alias" => Ok(TenantLabel::KeyAlias),
            "user" => Ok(TenantLabel::User),
            "end_user" => Ok(TenantLabel::EndUser),
            "tag" => Ok(TenantLabel::Tag),
            "request_id" => Err(MappingError::RequestIdLabel),
            other => Err(MappingError::UnknownTenantLabel(other.to_owned())),
        }
    }

    fn value(self, dims: &TenantDims) -> String {
        let value = match self {
            TenantLabel::Team => &dims.team,
            TenantLabel::KeyAlias => &dims.key_alias,
            TenantLabel::User => &dims.user,
            TenantLabel::EndUser => &dims.end_user,
            TenantLabel::Tag => &dims.tag,
        };
        value
            .as_deref()
            .filter(|text| !text.is_empty())
            .map_or_else(|| NONE.to_owned(), bounded)
    }
}

fn bounded(text: &str) -> String {
    text.chars().take(MAX_LABEL_CHARS).collect()
}

fn parse_labels(raw: &[String]) -> Result<Vec<TenantLabel>, MappingError> {
    let parsed: Result<BTreeSet<TenantLabel>, MappingError> =
        raw.iter().map(|label| TenantLabel::parse(label)).collect();
    Ok(parsed?.into_iter().collect())
}

/// `[telemetry.prometheus]`, validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrometheusConfig {
    tenant_labels: Vec<TenantLabel>,
    max_series_per_metric: usize,
    per_metric: BTreeMap<&'static str, Vec<TenantLabel>>,
}

impl Default for PrometheusConfig {
    fn default() -> Self {
        PrometheusConfig {
            tenant_labels: Vec::new(),
            max_series_per_metric: 10_000,
            per_metric: BTreeMap::new(),
        }
    }
}

impl PrometheusConfig {
    /// Validates the tenant labels, the series cap and the per-metric subsets. A subset may only
    /// narrow `tenant_labels`, and only the request counters of [`TENANT_METRICS`] take one.
    pub fn new(
        tenant_labels: &[String],
        max_series_per_metric: usize,
        per_metric: &BTreeMap<String, Vec<String>>,
    ) -> Result<PrometheusConfig, MappingError> {
        if max_series_per_metric == 0 {
            return Err(MappingError::ZeroSeriesCap);
        }
        let allowed = parse_labels(tenant_labels)?;
        let mut subsets = BTreeMap::new();
        for (metric, labels) in per_metric {
            let name = TENANT_METRICS
                .iter()
                .find(|known| **known == metric.as_str())
                .ok_or_else(|| MappingError::UnknownMetric(metric.clone()))?;
            let subset = parse_labels(labels)?;
            if let Some(wider) = subset.iter().find(|label| !allowed.contains(label)) {
                return Err(MappingError::WidenedLabels {
                    metric: metric.clone(),
                    label: wider.name().to_owned(),
                });
            }
            subsets.insert(*name, subset);
        }
        Ok(PrometheusConfig {
            tenant_labels: allowed,
            max_series_per_metric,
            per_metric: subsets,
        })
    }

    pub fn labels_of(&self, metric: &str) -> &[TenantLabel] {
        self.per_metric
            .get(metric)
            .map_or(self.tenant_labels.as_slice(), Vec::as_slice)
    }

    pub fn max_series_per_metric(&self) -> usize {
        self.max_series_per_metric
    }
}

/// Whether `name` is a legacy metric the gateway deliberately does not export.
pub fn is_absent_by_design(name: &str) -> bool {
    ABSENT_BY_DESIGN
        .iter()
        .any(|pattern| matches_pattern(pattern, name))
}

fn matches_pattern(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, tail)) => {
            name.len() >= head.len() + tail.len() && name.starts_with(head) && name.ends_with(tail)
        }
    }
}

/// The label sets that own a series, per organization: each whitelisted organization has its own
/// quota of `cap`, so one caller filling its quota cannot take another organization's series.
struct SeriesBound {
    cap: usize,
    seen: Mutex<HashMap<OrgId, HashSet<Vec<String>>>>,
}

impl SeriesBound {
    fn admit(&self, org: OrgId, labels: &[String]) -> bool {
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        let owned = seen.entry(org).or_default();
        if owned.contains(labels) {
            return true;
        }
        if owned.len() >= self.cap {
            return false;
        }
        owned.insert(labels.to_vec())
    }
}

/// A request counter with the configured tenant labels and a bound on its series.
pub(crate) struct TenantCounter {
    vec: CounterVec,
    tenant: Vec<TenantLabel>,
    bound: SeriesBound,
}

impl TenantCounter {
    pub(crate) fn new(
        registry: &Registry,
        name: &'static str,
        help: &str,
        base: &[&str],
        config: &PrometheusConfig,
    ) -> Result<TenantCounter, prometheus::Error> {
        let tenant = config.labels_of(name).to_vec();
        let names: Vec<&str> = base
            .iter()
            .copied()
            .chain(tenant.iter().map(|label| label.name()))
            .collect();
        let vec = CounterVec::new(Opts::new(name, help), &names)?;
        registry.register(Box::new(vec.clone()))?;
        Ok(TenantCounter {
            vec,
            tenant,
            bound: SeriesBound {
                cap: config.max_series_per_metric(),
                seen: Mutex::new(HashMap::new()),
            },
        })
    }

    /// Adds `by` to the series of `base` and the request's tenant values. `listed` is the caller's
    /// organization when it is whitelisted: any other caller has every tenant label set to
    /// `org_private`. Returns whether the tenant values were folded into `other` because the
    /// organization's series quota was reached.
    pub(crate) fn add(
        &self,
        base: &[&str],
        dims: &TenantDims,
        listed: Option<OrgId>,
        by: f64,
    ) -> bool {
        if self.tenant.is_empty() {
            self.vec.with_label_values(base).inc_by(by);
            return false;
        }
        let mut labels: Vec<String> = base.iter().map(|value| (*value).to_owned()).collect();
        let Some(org) = listed else {
            labels.extend(self.tenant.iter().map(|_| ORG_PRIVATE.to_owned()));
            let values: Vec<&str> = labels.iter().map(String::as_str).collect();
            self.vec.with_label_values(&values).inc_by(by);
            return false;
        };
        labels.extend(self.tenant.iter().map(|label| label.value(dims)));
        let folded = !self.bound.admit(org, &labels);
        if folded {
            labels.truncate(base.len());
            labels.extend(self.tenant.iter().map(|_| OTHER.to_owned()));
        }
        let values: Vec<&str> = labels.iter().map(String::as_str).collect();
        self.vec.with_label_values(&values).inc_by(by);
        folded
    }
}
