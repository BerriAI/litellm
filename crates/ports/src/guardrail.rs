//! Guardrail driver port (§8.20.1): one check interface for every vendor and local rule.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::GuardrailInput;
use litellm_domain::guardrails::mounts::MountCandidate;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{ApiKeyId, GuardrailId, ModelGroupId, OrgId, ProjectId, TeamId};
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

pub struct GuardrailCx<'a> {
    pub cfg: &'a ResolvedGuardrail,
    pub mode: Mode,
    pub input: &'a GuardrailInput,
    pub egress: &'a dyn Egress,
    pub models: &'a dyn ModelCaller,
}

pub trait GuardrailDriver: Send + Sync {
    fn name(&self) -> &'static str;

    fn supported_modes(&self) -> ModeSet;

    fn capabilities(&self) -> Capabilities;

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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyAttachment {
    pub policy: String,
    pub mounts: Vec<MountCandidate>,
}

pub trait PolicySource: Send + Sync {
    fn attachments<'a>(&'a self, ctx: &'a ResolveCtx) -> BoxFuture<'a, Vec<PolicyAttachment>>;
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
