//! Stored routing settings (§6.3, §7.4.7, §8.3, §8.4.1, §8.14.1; D27): `RoutingPolicy` is the only
//! shape of `model_groups.routing_policy`, `Endpoint` of `deployments.endpoint` and
//! `DeploymentParams` of `deployments.params`. Unknown fields fail to deserialize; `validate`
//! checks what the types cannot express.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::num::{NonZeroU16, NonZeroU32, NonZeroU64, NonZeroUsize};

use ipnet::IpNet;
use rust_decimal::Decimal;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use url::{Host, Url};

use crate::admission::models::ModelGroupKind;
use crate::admission::tags::{TagNameError, validate_tag_name};
use crate::controls::rules::GroupFlag;
use crate::controls::{is_never_forwarded, is_token};
use crate::net::is_internal_ip;
use crate::usage::detail::EndpointFamily;

use super::affinity::AffinityMode;
use super::budget_window::RoutingBudget;
use super::continuity::ContinuityPolicy;
use super::error_class::UpstreamErrorClass;
use super::fallback::FallbackPolicy;
use super::health::DEFAULT_COOLDOWN_MS;
use super::retry::RetryPolicy;
use super::strategy::Strategy;
use super::timeouts::Timeouts;

/// `litellm/constants.py` `DEFAULT_MAX_RETRIES`.
const DEFAULT_MAX_RETRIES: u32 = 2;
const DEFAULT_AFFINITY_TTL_S: NonZeroU32 = nz32(300);
const DEFAULT_REFRESH_SECS: NonZeroU32 = nz32(5);
const DEFAULT_IDLE_EVICT_SECS: NonZeroU32 = nz32(300);
const DEFAULT_DNS_TIMEOUT_MS: NonZeroU32 = nz32(2000);
const MIN_HEDGE_PARALLEL: u32 = 2;
/// Every parallel attempt is a billed upstream call; the design sets no limit, so a conservative one.
const MAX_HEDGE_PARALLEL: u32 = 5;
/// A hedge starts after at most the longest wait one attempt is given by default (the 600 s `ttft`);
/// a later start could never run inside any request budget the defaults allow.
const MAX_HEDGE_DELAY_MS: u64 = 600_000;
/// Every probe is a real, billed call to a deployment that is already failing, and the probing
/// job looks for due groups every few seconds: a shorter interval would turn a cooling deployment
/// into a stream of calls (§8.3).
pub const MIN_PROBE_INTERVAL_S: u32 = 30;
/// The upstream model of a wildcard deployment is a template around the captured name (§8.4.2.2).
pub const CAPTURE_PLACEHOLDER: &str = "{capture}";

const fn nz32(v: u32) -> NonZeroU32 {
    match NonZeroU32::new(v) {
        Some(n) => n,
        None => NonZeroU32::MIN,
    }
}

/// Router settings of one model group; a missing field takes its default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoutingPolicy {
    pub strategy: Strategy,
    pub retry: RetryPolicy,
    pub fallbacks: FallbackPolicy,
    pub cooldown: CooldownPolicy,
    pub affinity: Option<AffinityPolicy>,
    pub timeouts: TimeoutPolicy,
    pub continuity_unavailable: ContinuityPolicy,
    pub allow_lossy_fallback: bool,
    pub flags: BTreeSet<GroupFlag>,
    pub fastest_response: Option<Hedge>,
    pub probe_interval_s: Option<NonZeroU32>,
    /// Continue a stream that broke after the client saw plain text on another deployment, with
    /// the text as an assistant prefill (D46). Off unless the group asks; a request cannot.
    pub mid_stream_continuation: bool,
    /// Arguments of the strategy (`lar1`: `confidence_threshold_low`, `_medium`, `_high`).
    pub strategy_args: serde_json::Map<String, serde_json::Value>,
    /// A request from an agentic CLI (Claude Code, Codex) that sets no `drop_params` drops the
    /// parameters a deployment cannot take instead of failing (design A.3.13.3, `user-agent` row).
    /// On unless the group turns it off; the client cannot change it.
    pub agentic_cli_drop_params: bool,
}

impl Default for RoutingPolicy {
    fn default() -> RoutingPolicy {
        RoutingPolicy {
            strategy: Strategy::default(),
            retry: RetryPolicy::default(),
            fallbacks: FallbackPolicy::default(),
            cooldown: CooldownPolicy::default(),
            affinity: None,
            timeouts: TimeoutPolicy::default(),
            continuity_unavailable: ContinuityPolicy::default(),
            allow_lossy_fallback: false,
            flags: BTreeSet::new(),
            fastest_response: None,
            probe_interval_s: None,
            mid_stream_continuation: false,
            agentic_cli_drop_params: true,
            strategy_args: serde_json::Map::new(),
        }
    }
}

/// `cooldown_ms` is how long a tripped deployment stays cooling down (§8.3). `allowed_fails`
/// and `allowed_fails_per_class` are the group-level `allowed_fails` policy; both absent means
/// none is configured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CooldownPolicy {
    pub cooldown_ms: NonZeroU64,
    pub allowed_fails: Option<u32>,
    pub allowed_fails_per_class: BTreeMap<UpstreamErrorClass, u32>,
}

impl Default for CooldownPolicy {
    fn default() -> CooldownPolicy {
        CooldownPolicy {
            cooldown_ms: NonZeroU64::new(DEFAULT_COOLDOWN_MS).unwrap_or(NonZeroU64::MIN),
            allowed_fails: None,
            allowed_fails_per_class: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AffinityPolicy {
    pub mode: AffinityMode,
    #[serde(default = "default_affinity_ttl")]
    pub ttl_s: NonZeroU32,
    /// Messages hashed by `AffinityMode::PromptPrefix`.
    #[serde(default = "default_prefix_messages")]
    pub prefix_messages: NonZeroUsize,
}

fn default_affinity_ttl() -> NonZeroU32 {
    DEFAULT_AFFINITY_TTL_S
}

fn default_prefix_messages() -> NonZeroUsize {
    NonZeroUsize::MIN
}

/// `max_retries` sets the request budget `ttft × (1 + max_retries)` (§8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TimeoutPolicy {
    pub timeouts: Timeouts,
    pub max_retries: u32,
}

impl Default for TimeoutPolicy {
    fn default() -> TimeoutPolicy {
        TimeoutPolicy {
            timeouts: Timeouts::default(),
            max_retries: DEFAULT_MAX_RETRIES,
        }
    }
}

/// `fastest_response`: up to `max_parallel` attempts, each started `hedge_delay_ms` after the
/// previous one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hedge {
    pub max_parallel: u32,
    pub hedge_delay_ms: u64,
}

/// A stored setting the types accept but the rules do not.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyError {
    #[error("retry base_ms {base_ms} exceeds max_ms {max_ms}")]
    RetryBackoff { base_ms: u64, max_ms: u64 },
    #[error("every timeout must be positive")]
    ZeroTimeout,
    #[error(
        "fastest_response.max_parallel must be in {MIN_HEDGE_PARALLEL}..={MAX_HEDGE_PARALLEL}, got {0}"
    )]
    HedgeParallel(u32),
    #[error("fastest_response.hedge_delay_ms must be at most {MAX_HEDGE_DELAY_MS}, got {0}")]
    HedgeDelay(u64),
    #[error("probe_interval_s must be at least {MIN_PROBE_INTERVAL_S}, got {0}")]
    ProbeInterval(u32),
    #[error("{field} `{tag}`: {error}")]
    Tag {
        field: &'static str,
        tag: String,
        error: TagNameError,
    },
    #[error(
        "endpoint base_url must be http(s) with a host and without userinfo, query or fragment"
    )]
    EndpointUrl,
    #[error("k8s service_host must be a lowercase DNS name")]
    K8sHost,
    #[error("k8s path_prefix must be empty or an absolute path")]
    K8sPathPrefix,
    #[error("k8s allowed_cidrs must not be empty")]
    K8sNoCidrs,
    #[error("a k8s service endpoint is only allowed on a global deployment")]
    K8sPrivate,
    #[error("an organization deployment must not target an internal address or localhost")]
    InternalAddress,
    #[error("forward_headers entry `{0}` is not a lowercase header name")]
    HeaderName(String),
    #[error("forward_headers entry `{0}` is never forwarded upstream")]
    NeverForwarded(String),
    #[error("clientside_credentials origin `{0}` is neither an http(s) origin nor a `.suffix`")]
    Origin(String),
    #[error("clientside_credentials mode api_key_and_base needs allowed_origins")]
    NoOrigins,
    #[error("`provisioned` is not an endpoint")]
    ExtraEndpoint,
    #[error("extra endpoint {0:?} has no price")]
    ExtraEndpointUnpriced(EndpointFamily),
    #[error("params_remove entries must not be empty")]
    EmptyParam,
    #[error("realtime_transcription_models entries must be non-empty names without surrounding spaces")]
    TranscriptionModelName,
    #[error("realtime transcription model `{0}` has no price")]
    TranscriptionModelUnpriced(String),
    #[error(
        "upstream_model must contain `{CAPTURE_PLACEHOLDER}` exactly once in a wildcard group and never in an exact one"
    )]
    UpstreamModel,
    #[error("budget.max_budget must be greater than zero")]
    RoutingBudget,
    #[error("tag_regex `{0}` is not a valid pattern")]
    TagRegex(String),
    #[error("max_call_seconds needs webrtc_allowed")]
    CallSecondsWithoutWebrtc,
    #[error("agent_max_cost must be greater than zero")]
    AgentMaxCost,
    #[error("a video deployment must declare failed_job_billing (charged or free)")]
    FailedJobBillingUndeclared,
    #[error("failed_job_billing must be charged or free")]
    FailedJobBillingValue,
    #[error("lar1 thresholds must satisfy 0 < low < medium < high < 1")]
    Lar1Thresholds,
}

impl RoutingPolicy {
    pub fn validate(&self) -> Result<(), PolicyError> {
        if self.retry.base_ms > self.retry.max_ms {
            return Err(PolicyError::RetryBackoff {
                base_ms: self.retry.base_ms,
                max_ms: self.retry.max_ms,
            });
        }
        if !self.timeouts.timeouts.all_positive() {
            return Err(PolicyError::ZeroTimeout);
        }
        if let Some(hedge) = self.fastest_response
            && !(MIN_HEDGE_PARALLEL..=MAX_HEDGE_PARALLEL).contains(&hedge.max_parallel)
        {
            return Err(PolicyError::HedgeParallel(hedge.max_parallel));
        }
        if let Some(hedge) = self.fastest_response
            && hedge.hedge_delay_ms > MAX_HEDGE_DELAY_MS
        {
            return Err(PolicyError::HedgeDelay(hedge.hedge_delay_ms));
        }
        if let Some(interval) = self.probe_interval_s
            && interval.get() < MIN_PROBE_INTERVAL_S
        {
            return Err(PolicyError::ProbeInterval(interval.get()));
        }
        if self.strategy == Strategy::Lar1
            && super::lar1::Thresholds::from_args(&self.strategy_args).is_err()
        {
            return Err(PolicyError::Lar1Thresholds);
        }
        Ok(())
    }
}

fn tag_name(field: &'static str, tag: &str) -> Result<(), PolicyError> {
    validate_tag_name(tag).map_err(|error| PolicyError::Tag {
        field,
        tag: tag.to_owned(),
        error,
    })
}

/// Deployment tags take part in tag routing, so they obey the tag name rules.
pub fn validate_deployment_tags(tags: &[String]) -> Result<(), PolicyError> {
    tags.iter().try_for_each(|tag| tag_name("tags", tag))
}

/// The upstream model of a wildcard group's deployment is a template with one
/// [`CAPTURE_PLACEHOLDER`]; an exact group's names one model.
pub fn validate_upstream_model(
    kind: ModelGroupKind,
    upstream_model: &str,
) -> Result<(), PolicyError> {
    let placeholders = upstream_model.matches(CAPTURE_PLACEHOLDER).count();
    let valid = !upstream_model.is_empty()
        && match kind {
            ModelGroupKind::Wildcard => placeholders == 1,
            ModelGroupKind::Exact => placeholders == 0,
            ModelGroupKind::SmartRouter => false,
        };
    if valid {
        Ok(())
    } else {
        Err(PolicyError::UpstreamModel)
    }
}

/// Where a deployment's requests go (§8.14.1). Persisted with a `kind` tag: `url` or
/// `k8s_service`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Endpoint {
    Url {
        #[serde(deserialize_with = "base_url")]
        base_url: Url,
    },
    K8sService(K8sEndpoint),
}

/// The `url` crate's own error quotes the input, which may carry userinfo (E-T9-1 ⑤).
fn base_url<'de, D: Deserializer<'de>>(d: D) -> Result<Url, D::Error> {
    let raw = String::deserialize(d)?;
    Url::parse(&raw).map_err(|e| D::Error::custom(format!("invalid base_url: {e}")))
}

impl Endpoint {
    /// `global` is false for an organization's private deployment: it may not use a
    /// `K8sService` endpoint (§8.14.1) nor a `Url` naming an internal address literal or
    /// `localhost` (E-T9-1 ⑦). Names that resolve to internal addresses are refused after DNS,
    /// at connect time.
    pub fn validate(&self, global: bool) -> Result<(), PolicyError> {
        match self {
            Endpoint::Url { base_url } => {
                validate_base_url(base_url)?;
                if global || !names_internal_host(base_url) {
                    Ok(())
                } else {
                    Err(PolicyError::InternalAddress)
                }
            }
            Endpoint::K8sService(_) if !global => Err(PolicyError::K8sPrivate),
            Endpoint::K8sService(k8s) => k8s.validate(),
        }
    }
}

fn names_internal_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(ip)) => is_internal_ip(IpAddr::V4(ip)),
        Some(Host::Ipv6(ip)) => is_internal_ip(IpAddr::V6(ip)),
        Some(Host::Domain(name)) => name.trim_end_matches('.').eq_ignore_ascii_case("localhost"),
        None => true,
    }
}

fn validate_base_url(url: &Url) -> Result<(), PolicyError> {
    let well_formed = matches!(url.scheme(), "http" | "https")
        && url.host_str().is_some_and(|h| !h.is_empty())
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if well_formed {
        Ok(())
    } else {
        Err(PolicyError::EndpointUrl)
    }
}

/// A Kubernetes Service whose pods are balanced client-side (§8.14.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct K8sEndpoint {
    pub scheme: K8sScheme,
    pub service_host: String,
    pub port: NonZeroU16,
    #[serde(default)]
    pub path_prefix: String,
    #[serde(default)]
    pub selection: PodSelection,
    #[serde(default = "default_refresh_secs")]
    pub refresh_secs: NonZeroU32,
    #[serde(default = "default_idle_evict_secs")]
    pub idle_evict_secs: NonZeroU32,
    #[serde(default = "default_dns_timeout_ms")]
    pub dns_timeout_ms: NonZeroU32,
    pub allowed_cidrs: Vec<IpNet>,
}

fn default_refresh_secs() -> NonZeroU32 {
    DEFAULT_REFRESH_SECS
}

fn default_idle_evict_secs() -> NonZeroU32 {
    DEFAULT_IDLE_EVICT_SECS
}

fn default_dns_timeout_ms() -> NonZeroU32 {
    DEFAULT_DNS_TIMEOUT_MS
}

impl K8sEndpoint {
    /// The Service address, `scheme://host:port` followed by `path_prefix`: the one place that
    /// spells it. Pods are chosen behind it by the connection layer.
    pub fn service_url(&self) -> Result<Url, url::ParseError> {
        let scheme = match self.scheme {
            K8sScheme::Http => "http",
            K8sScheme::Https => "https",
        };
        Url::parse(&format!(
            "{scheme}://{}:{}{}",
            self.service_host, self.port, self.path_prefix
        ))
    }

    fn validate(&self) -> Result<(), PolicyError> {
        let is_dns_name = matches!(
            Host::parse(&self.service_host),
            Ok(Host::Domain(ref d)) if *d == self.service_host
        );
        if !is_dns_name {
            return Err(PolicyError::K8sHost);
        }
        let path_ok = self.path_prefix.is_empty()
            || (self.path_prefix.starts_with('/')
                && !self.path_prefix.contains(['?', '#', '\\'])
                && !self.path_prefix.chars().any(char::is_whitespace));
        if !path_ok {
            return Err(PolicyError::K8sPathPrefix);
        }
        if self.allowed_cidrs.is_empty() {
            return Err(PolicyError::K8sNoCidrs);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum K8sScheme {
    Http,
    Https,
}

/// `SessionAffinity` falls back to round robin for a request without a session id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PodSelection {
    #[default]
    RoundRobin,
    SessionAffinity,
}

/// Per-deployment settings (§6.3, §7.3.3, §7.4.7, §8.4.1): every one can only narrow what the
/// provider spec allows.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DeploymentParams {
    pub unsupported_params: UnsupportedPolicy,
    pub params_remove: BTreeSet<String>,
    /// Endpoints the spec does not declare but the upstream serves (§7.3.3).
    pub extra_endpoints: BTreeSet<EndpointFamily>,
    /// Lowercase names of request headers forwarded upstream (§8.4.1).
    pub forward_headers: BTreeSet<String>,
    pub clientside_credentials: Option<ClientCredentials>,
    pub prompt_template: Option<PromptTemplate>,
    /// Azure `api-version` values a client may choose (A.3.13).
    pub client_api_versions: BTreeSet<String>,
    pub forward_end_user_as_user: bool,
    /// May only lower the adapter's `max_batch` (D45).
    pub embeddings_max_batch: Option<NonZeroU32>,
    /// Deployment location such as region, project or location; identity lives in the credential.
    pub provider: BTreeMap<String, String>,
    /// `/v1/realtime/calls` is open only to a deployment that declares it (§8.18.3).
    pub webrtc_allowed: bool,
    /// Longest realtime call; the admission upper bound is this times the audio price.
    pub max_call_seconds: Option<NonZeroU32>,
    /// The deployment serves `CompactProvider` (§8.18.4.4).
    pub compact: bool,
    /// The provider stores conversations for this deployment (§8.18.4.6).
    pub conversation_store: bool,
    /// Session cap on response output tokens (§8.18.5.3).
    pub max_response_output_tokens: Option<NonZeroU32>,
    /// The input transcription models a realtime session may name (§8.18.5.5, ruling 132). Each
    /// one is priced from its own catalog entry; a session that names another is refused.
    pub realtime_transcription_models: BTreeSet<String>,
    /// Upper bound on the cost of one agent interaction.
    pub agent_max_cost: Option<Decimal>,
    /// How a failed asynchronous job is settled; a video deployment must declare it
    /// (`check_failed_job_billing`).
    pub failed_job_billing: Option<FailedJobBilling>,
    /// The deployment's own say in tag routing (§8.24.8).
    pub tag_routing: DeploymentTagRouting,
    /// The routing budget of the deployment (§8.24.8): above it the deployment is left out of
    /// routing for the rest of the window. A routing preference, not the hard budget of §8.2.
    pub budget: Option<RoutingBudget>,
}

/// Tag routing switches of one deployment (§8.24.8).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DeploymentTagRouting {
    /// Switches tag filtering on for the whole group.
    pub enable_tag_filtering: bool,
    /// Patterns matched against `"User-Agent: <ua>"` when no tag matched.
    pub tag_regex: Vec<String>,
    /// Lets a request that matches no tag reach the group (bound by inherited tags).
    pub allow_fail_open: bool,
}

/// Every extra endpoint of `params` must be priced (§7.3.3): `priced` says whether the catalog or an
/// override gives the family a price.
pub fn check_extra_endpoints(
    params: &DeploymentParams,
    priced: &dyn Fn(EndpointFamily) -> bool,
) -> Result<(), PolicyError> {
    params
        .extra_endpoints
        .iter()
        .find(|family| !priced(**family))
        .map_or(Ok(()), |family| {
            Err(PolicyError::ExtraEndpointUnpriced(*family))
        })
}

/// Every realtime transcription model of `params` must be priced (ruling 132, ruling 71): `priced`
/// says whether the catalog or an override prices the model's transcription.
pub fn check_transcription_models(
    params: &DeploymentParams,
    priced: &dyn Fn(&str) -> bool,
) -> Result<(), PolicyError> {
    params
        .realtime_transcription_models
        .iter()
        .find(|model| !priced(model))
        .map_or(Ok(()), |model| {
            Err(PolicyError::TranscriptionModelUnpriced(model.clone()))
        })
}

/// A video deployment must declare how a failed job is billed; there is no default (user ruling
/// 76, §8.18.3 D). `serves_video` says whether the deployment is one: its model is priced for
/// video seconds, or it is a wildcard deployment whose adapter serves video jobs.
pub fn check_failed_job_billing(
    params: &DeploymentParams,
    serves_video: bool,
) -> Result<(), PolicyError> {
    if serves_video && params.failed_job_billing.is_none() {
        Err(PolicyError::FailedJobBillingUndeclared)
    } else {
        Ok(())
    }
}

/// Settlement of an async job whose upstream run failed (§8.18.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailedJobBilling {
    Charged,
    Free,
}

impl DeploymentParams {
    pub fn validate(&self) -> Result<(), PolicyError> {
        if self.max_call_seconds.is_some() && !self.webrtc_allowed {
            return Err(PolicyError::CallSecondsWithoutWebrtc);
        }
        if self
            .agent_max_cost
            .is_some_and(|cost| cost <= Decimal::ZERO)
        {
            return Err(PolicyError::AgentMaxCost);
        }
        if self.params_remove.iter().any(String::is_empty) {
            return Err(PolicyError::EmptyParam);
        }
        if self
            .realtime_transcription_models
            .iter()
            .any(|model| model.trim().is_empty() || model.trim() != model)
        {
            return Err(PolicyError::TranscriptionModelName);
        }
        if self.extra_endpoints.contains(&EndpointFamily::Provisioned) {
            return Err(PolicyError::ExtraEndpoint);
        }
        self.forward_headers.iter().try_for_each(|name| {
            if !is_token(name) || name.bytes().any(|b| b.is_ascii_uppercase()) {
                Err(PolicyError::HeaderName(name.clone()))
            } else if is_never_forwarded(name) {
                Err(PolicyError::NeverForwarded(name.clone()))
            } else {
                Ok(())
            }
        })?;
        if self
            .budget
            .as_ref()
            .is_some_and(|budget| !budget.is_valid())
        {
            return Err(PolicyError::RoutingBudget);
        }
        if let Some(pattern) = self
            .tag_routing
            .tag_regex
            .iter()
            .find(|pattern| regex::Regex::new(pattern).is_err())
        {
            return Err(PolicyError::TagRegex(pattern.clone()));
        }
        self.clientside_credentials
            .as_ref()
            .map_or(Ok(()), ClientCredentials::validate)
    }
}

/// What happens to a request parameter the deployment does not support (§7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnsupportedPolicy {
    #[default]
    Reject,
    Drop,
}

/// BYOK per request (§8.4.1.3). `allowed_origins` entries are exact `scheme://host[:port]`
/// origins or `.suffix` host suffixes; they bound a request's `api_base`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientCredentials {
    pub mode: ClientCredentialsMode,
    #[serde(default)]
    pub allowed_origins: Vec<String>,
}

impl ClientCredentials {
    fn validate(&self) -> Result<(), PolicyError> {
        if self.mode == ClientCredentialsMode::ApiKeyAndBase && self.allowed_origins.is_empty() {
            return Err(PolicyError::NoOrigins);
        }
        match self.allowed_origins.iter().find(|o| !is_origin_entry(o)) {
            Some(bad) => Err(PolicyError::Origin(bad.clone())),
            None => Ok(()),
        }
    }
}

pub(crate) fn is_origin_entry(entry: &str) -> bool {
    if let Some(suffix) = entry.strip_prefix('.') {
        return matches!(Host::parse(suffix), Ok(Host::Domain(ref d)) if d == suffix);
    }
    Url::parse(entry).is_ok_and(|url| {
        matches!(url.scheme(), "http" | "https") && url.origin().ascii_serialization() == entry
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientCredentialsMode {
    ApiKey,
    ApiKeyAndBase,
}

/// Renders chat messages into one prompt for prompt-only upstreams (§7.5.1 R2), as
/// `litellm/litellm_core_utils/prompt_templates/factory.py` `custom_prompt`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PromptTemplate {
    pub roles: BTreeMap<String, RoleAffixes>,
    pub initial_prompt_value: String,
    pub final_prompt_value: String,
    pub bos_token: String,
    pub eos_token: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoleAffixes {
    pub pre_message: String,
    pub post_message: String,
}
