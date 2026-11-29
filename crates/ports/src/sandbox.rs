//! The gateway's view of the sandbox runner (design §8.10.13, plan P7 Task 7). `sandbox-runner`
//! may reference only this module of `ports`.

use std::future::Future;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{InstanceId, McpServerId, McpStdioSpecId, OrgId, UserId};
use litellm_domain::sandbox::instance::InstanceState;
use litellm_domain::sandbox::spec::InstanceKey;
use litellm_util::secret::SecretValue;
use url::Url;

/// A stdio spec at one immutable version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecRef {
    pub spec_id: McpStdioSpecId,
    pub version: u32,
}

/// Secrets sealed to the runner's public key, one envelope per request.
#[derive(Clone, PartialEq, Eq)]
pub struct SealedEnvelope(pub Vec<u8>);

impl std::fmt::Debug for SealedEnvelope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SealedEnvelope(..)")
    }
}

/// Why an instance is started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    ToolCall,
    CatalogScan,
    HealthProbe,
    Harness,
    CodeExec,
}

impl Purpose {
    pub fn name(self) -> &'static str {
        match self {
            Purpose::ToolCall => "tool_call",
            Purpose::CatalogScan => "catalog_scan",
            Purpose::HealthProbe => "health_probe",
            Purpose::Harness => "harness",
            Purpose::CodeExec => "code_exec",
        }
    }

    pub fn parse(name: &str) -> Option<Purpose> {
        [
            Purpose::ToolCall,
            Purpose::CatalogScan,
            Purpose::HealthProbe,
            Purpose::Harness,
            Purpose::CodeExec,
        ]
        .into_iter()
        .find(|p| p.name() == name)
    }
}

#[derive(Debug, Clone)]
pub struct EnsureRequest {
    pub key: InstanceKey,
    pub spec: SpecRef,
    pub secrets: SealedEnvelope,
    pub org: OrgId,
    pub purpose: Purpose,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsureResponse {
    pub instance_id: InstanceId,
    pub bridge_url: Url,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RunnerError {
    #[error("sandbox runner unavailable")]
    Unavailable,
    #[error("sandbox quota exceeded")]
    QuotaExceeded { retry_after: Duration },
    #[error("sandbox runner rejected the request: {0}")]
    Rejected(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceInfo {
    pub instance_id: InstanceId,
    pub key: InstanceKey,
    pub org: OrgId,
    pub state: InstanceState,
}

/// Where and how to reach the stdio bridge of an instance. `token` is the short-lived request
/// token and is never logged.
#[derive(Debug, Clone)]
pub struct BridgeEndpoint {
    pub url: Url,
    pub token: SecretValue,
}

pub trait SandboxRunner: Send + Sync {
    fn ensure(
        &self,
        request: &EnsureRequest,
    ) -> impl Future<Output = Result<EnsureResponse, RunnerError>> + Send;

    fn delete_instance(
        &self,
        instance: &InstanceId,
    ) -> impl Future<Output = Result<(), RunnerError>> + Send;

    fn list_instances(
        &self,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<InstanceInfo>, RunnerError>> + Send;

    fn bridge_client(
        &self,
        instance: &InstanceId,
    ) -> impl Future<Output = Result<BridgeEndpoint, RunnerError>> + Send;
}

/// One runner instance as the gateway sees it through the read-only database view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceViewRow {
    pub instance_id: InstanceId,
    pub server: McpServerId,
    pub org: Option<OrgId>,
    pub user: Option<UserId>,
    pub spec_version: u32,
    pub isolation_key: String,
    pub state: InstanceState,
    pub backend: String,
    pub created_at: Timestamp,
    pub last_used_at: Timestamp,
    pub expires_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InstanceViewError {
    #[error("database error: {0}")]
    Db(String),
}

/// The gateway's only database access to runner state: reads of `sandbox.instances_view`. There
/// is no write path.
pub trait SandboxInstanceView: Send + Sync {
    /// Live and past instances, newest first; `org` narrows to one organization.
    fn list(
        &self,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<InstanceViewRow>, InstanceViewError>> + Send;
}

/// One answer of the stdio bridge: the JSON-RPC body, empty for an accepted notification, and the
/// MCP session id the bridge assigned to an `initialize`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeResponse {
    pub session: Option<String>,
    pub body: Vec<u8>,
}

/// Sends JSON-RPC messages to the process behind an instance. Every call is authenticated by a
/// request token signed for that call alone.
pub trait BridgeTransport: Send + Sync {
    fn post(
        &self,
        instance: &InstanceId,
        session: Option<&str>,
        body: Vec<u8>,
    ) -> impl Future<Output = Result<BridgeResponse, RunnerError>> + Send;

    /// Ends the MCP session, which recycles the process of a per-session instance.
    fn end_session(
        &self,
        instance: &InstanceId,
        session: &str,
    ) -> impl Future<Output = Result<(), RunnerError>> + Send;
}

/// Seals resolved secrets to the runner for one instance key.
pub trait EnvelopeSealer: Send + Sync {
    fn seal(
        &self,
        key: &InstanceKey,
        entries: &[(String, SecretValue)],
    ) -> Result<SealedEnvelope, RunnerError>;
}

/// What a harness session asks the runner for. `session_key` is the callback key of this session
/// alone: the client seals it to the runner, and it is never logged or stored by the gateway.
#[derive(Debug, Clone)]
pub struct HarnessEnsure {
    pub session: litellm_domain::ids::HarnessSessionId,
    pub org: OrgId,
    pub profile: litellm_domain::ids::SandboxProfileId,
    pub harness: litellm_domain::sandbox::harness::Harness,
    pub session_key: SecretValue,
    pub max_session_seconds: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessEnsured {
    pub runner_id: String,
}

/// The runner's harness workload: one runner-side session per gateway session.
pub trait HarnessRunner: Send + Sync {
    fn create_session(
        &self,
        request: &HarnessEnsure,
    ) -> impl Future<Output = Result<HarnessEnsured, RunnerError>> + Send;

    fn delete_session(
        &self,
        session: litellm_domain::ids::HarnessSessionId,
    ) -> impl Future<Output = Result<(), RunnerError>> + Send;
}
