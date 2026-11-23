//! Guardrail driver port (§8.20.1): one check interface for every vendor and local rule.

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{GuardrailInput, RequestFacts};
use litellm_domain::guardrails::mounts::MountCandidate;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{ApiKeyId, GuardrailId, ModelGroupId, OrgId, ProjectId, TeamId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::platform::policy::pipeline::Pipeline;
use litellm_domain::usage::GuardrailUnitName;
use litellm_util::secret::SecretValue;

use crate::egress::Egress;
use crate::integration::ConfigError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModeSet(u8);

fn bit(mode: Mode) -> u8 {
    match mode {
        Mode::PreCall => 1,
        Mode::PostCall => 1 << 1,
        Mode::DuringCall => 1 << 2,
        Mode::LoggingOnly => 1 << 3,
        Mode::PreMcpCall => 1 << 4,
        Mode::DuringMcpCall => 1 << 5,
        Mode::PostMcpCall => 1 << 6,
        Mode::RealtimeInputTranscription => 1 << 7,
    }
}

impl ModeSet {
    pub fn of(modes: &[Mode]) -> ModeSet {
        ModeSet(modes.iter().fold(0, |set, mode| set | bit(*mode)))
    }

    pub fn contains(self, mode: Mode) -> bool {
        self.0 & bit(mode) != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Capabilities {
    pub block: bool,
    pub mask: bool,
    pub modify: bool,
    pub route: bool,
    pub flag: bool,
    pub reversible_mask: bool,
    pub stream_incremental: bool,
}

/// A guardrail instance with its secrets opened. `Debug` prints secret names only.
#[derive(Clone)]
pub struct ResolvedGuardrail {
    pub id: GuardrailId,
    pub driver: String,
    pub config: serde_json::Value,
    pub secrets: BTreeMap<String, SecretValue>,
}

impl fmt::Debug for ResolvedGuardrail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedGuardrail")
            .field("id", &self.id)
            .field("driver", &self.driver)
            .field("config", &self.config)
            .field("secrets", &self.secrets.keys().collect::<Vec<_>>())
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCallRequest {
    pub system: Option<String>,
    pub user: String,
    pub max_output_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCallReply {
    pub text: String,
    pub tokens_in: u64,
    pub tokens_out: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ModelCallError {
    #[error("model group unavailable")]
    Unavailable,
    #[error("model call timed out")]
    Timeout,
    #[error("model call rejected")]
    Rejected,
}

/// How LLM-backed drivers reach a model: through the gateway's own routing and billing, never
/// through an unmetered client.
pub trait ModelCaller: Send + Sync {
    fn call<'a>(
        &'a self,
        group: &'a str,
        req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>>;
}

/// The units a vendor bills one check for: a count per started `per_unit` characters of the
/// inspected text, or per image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitBasis {
    Chars { per_unit: NonZeroU64 },
    Images,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitRule {
    pub unit: GuardrailUnitName,
    pub basis: UnitBasis,
}

/// How a driver that costs money is metered. The catalog entry `provider`/`model` (mode
/// `guardrail`) prices the units. `free_on_failure` is the driver's contract that a check that
/// failed was not billed. A driver that calls models declares a `Metering` (with no `units` when
/// the model calls are its only cost) so that its `pre_call` check runs after admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metering {
    pub provider: String,
    pub model: String,
    pub units: Vec<UnitRule>,
    pub in_spend: bool,
    pub free_on_failure: bool,
}

/// The units one check was billed, reported by the driver from the vendor's answer, and whether
/// the runner handed the check to the driver at all.
#[derive(Debug, Default)]
pub struct UnitMeter {
    units: Mutex<BTreeMap<GuardrailUnitName, u64>>,
    called: AtomicBool,
}

impl UnitMeter {
    pub fn report(&self, unit: GuardrailUnitName, count: u64) {
        let mut units = self.units.lock().unwrap_or_else(PoisonError::into_inner);
        let total = units.entry(unit).or_default();
        *total = total.saturating_add(count);
    }

    pub fn take(&self) -> BTreeMap<GuardrailUnitName, u64> {
        std::mem::take(&mut *self.units.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub fn mark_called(&self) {
        self.called.store(true, Ordering::Release);
    }

    pub fn called(&self) -> bool {
        self.called.load(Ordering::Acquire)
    }
}

pub struct GuardrailCx<'a> {
    pub cfg: &'a ResolvedGuardrail,
    pub mode: Mode,
    pub input: &'a GuardrailInput,
    pub request: &'a RequestFacts,
    pub now: jiff::Timestamp,
    pub egress: &'a dyn Egress,
    pub models: &'a dyn ModelCaller,
    pub units: &'a UnitMeter,
}

pub trait GuardrailDriver: Send + Sync {
    fn name(&self) -> &'static str;

    fn supported_modes(&self) -> ModeSet;

    fn capabilities(&self) -> Capabilities;

    /// `None` for a driver that costs nothing.
    fn metering(&self, _cfg: &ResolvedGuardrail) -> Option<Metering> {
        None
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>>;

    fn validate<'a>(&'a self, cfg: &'a ResolvedGuardrail)
    -> BoxFuture<'a, Result<(), ConfigError>>;
}

/// The request facts a policy attachment can match on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResolveCtx {
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub key: Option<ApiKeyId>,
    pub model_group: Option<ModelGroupId>,
    pub tags: Vec<String>,
    pub policy: PolicyFacts,
}

/// What the policy engine reads of a request beyond the entities it names (§8.23.2).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PolicyFacts {
    pub key_alias: Option<String>,
    pub model: Option<String>,
    pub route: Option<String>,
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// The policies attached directly to the caller's key, project, team and user.
    pub direct: Vec<String>,
    /// The `policies` of the request body.
    pub requested: Vec<String>,
    /// Whether the caller holds `policy:test`, which a `policy_<uuid>` entry needs.
    pub may_test: bool,
}

/// A policy's pipeline with the guardrails its steps name, by name. A name that is not in the
/// configuration is absent: its step cannot run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinePlan {
    pub policy: String,
    pub pipeline: Pipeline,
    pub guardrails: BTreeMap<String, GuardrailId>,
}

/// One policy that applies to a request: why it applies, and the guardrails it mounts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyAttachment {
    pub policy: String,
    pub via: String,
    pub mounts: Vec<MountCandidate>,
    pub pipeline: Option<PipelinePlan>,
}

/// Why the policies of a request cannot be collected. No variant carries request content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PolicyFailure {
    #[error("a policy that applies cannot be resolved")]
    Unresolvable,
    #[error("the request names a policy that does not exist")]
    UnknownPolicy,
    #[error("a policy version can only be named by a caller that may test policies")]
    TestForbidden,
    #[error("feature `{}` requires a license", feature.id())]
    LicenseRequired { feature: FeatureId },
}

pub trait PolicySource: Send + Sync {
    fn attachments<'a>(
        &'a self,
        ctx: &'a ResolveCtx,
    ) -> BoxFuture<'a, Result<Vec<PolicyAttachment>, PolicyFailure>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RoutePinError {
    #[error("route pin store unavailable")]
    Unavailable,
    #[error("route pin is corrupt")]
    Corrupt,
}

/// The model group a `Route` verdict pinned a session to (§8.20.3 `sticky_session_routing`).
/// Keys are per organization, so one tenant's session id never reaches another's pin.
pub trait RoutePins: Send + Sync {
    fn get<'a>(
        &'a self,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<ModelGroupId>, RoutePinError>>;

    fn set<'a>(
        &'a self,
        org: OrgId,
        session: &'a str,
        group: ModelGroupId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), RoutePinError>>;
}
