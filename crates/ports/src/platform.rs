//! Platform resource persistence and the outbound seam of the agent registry (design §8.23.7).

use std::future::Future;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::{AgentId, GrantId, OrgId, ProjectId, TeamId, UserId};
use litellm_domain::platform::agent::record::{Agent, AgentSpec};
use litellm_util::secret::SecretValue;
use url::Url;

use crate::config::Grantee;
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AgentRepoError {
    #[error("not found")]
    NotFound,
    #[error("an agent of this owner already uses the name")]
    DuplicateName,
    #[error("the agent changed since it was read")]
    VersionConflict,
    #[error("a referenced row does not exist")]
    DanglingReference,
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    #[error("the agent's secrets could not be sealed or opened")]
    Secrets,
    #[error("database error: {0}")]
    Db(String),
}

/// Seals what an agent holds secret (its static headers and its kill switch) under the data key of
/// the system team of its owner: the organization's `org-system` team, the platform's for a global
/// agent. The team is recorded with the row, so opening does not depend on the configuration.
pub trait AgentSealer: Send + Sync {
    fn seal<'a>(
        &'a self,
        owner: Option<OrgId>,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<(TeamId, Vec<u8>), crate::blob::SealFailure>>;

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, crate::blob::SealFailure>>;
}

/// What `create` did: stored a new agent, or answered a retry with the agent the key made.
#[derive(Debug, Clone, PartialEq)]
pub struct Created {
    pub agent: Agent,
    pub replayed: bool,
}

/// Who a caller is for the purpose of seeing agents: its organization and, when the caller has
/// them, its team and project (grants to any of the three make a global agent visible).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgentScope {
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgentGrant {
    pub id: GrantId,
    pub grantee: Grantee,
    /// The organization the grantee belongs to.
    pub org: OrgId,
}

/// Agent registry persistence. Each write is one transaction that writes the row, bumps the
/// configuration revision of its scope and records the audit entry with its outbox event.
pub trait AgentRepo: Send + Sync {
    fn create(
        &self,
        audit: &AuditEntry,
        id: AgentId,
        spec: &AgentSpec,
        created_by: Option<UserId>,
        idempotency: Option<&crate::idempotency::IdempotencyKey>,
    ) -> impl Future<Output = Result<Created, AgentRepoError>> + Send;

    /// A live agent; a deleted one is `None`.
    fn get(
        &self,
        id: AgentId,
    ) -> impl Future<Output = Result<Option<Agent>, AgentRepoError>> + Send;

    fn list_all(&self) -> impl Future<Output = Result<Vec<Agent>, AgentRepoError>> + Send;

    /// The live agents owned by `scope.org`, and the global ones granted to its organization,
    /// team or project, directly or through an access group.
    fn list_visible(
        &self,
        scope: AgentScope,
    ) -> impl Future<Output = Result<Vec<Agent>, AgentRepoError>> + Send;

    /// Replaces the spec of `id` at `expected_version` and returns the new version. The owner of
    /// an agent never changes.
    fn update(
        &self,
        audit: &AuditEntry,
        id: AgentId,
        expected_version: u64,
        spec: &AgentSpec,
    ) -> impl Future<Output = Result<u64, AgentRepoError>> + Send;

    /// Publishes a global agent: its visibility becomes `public`.
    fn make_public(
        &self,
        audit: &AuditEntry,
        id: AgentId,
        expected_version: u64,
    ) -> impl Future<Output = Result<u64, AgentRepoError>> + Send;

    /// Soft-deletes `id`; its grants and access group memberships are removed with it.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: AgentId,
    ) -> impl Future<Output = Result<(), AgentRepoError>> + Send;

    /// Records a fired kill switch in the audit log and, when `disable` is set, sets
    /// `enabled = false` in the same transaction.
    fn record_kill_switch(
        &self,
        audit: &AuditEntry,
        id: AgentId,
        details: &serde_json::Value,
        disable: bool,
    ) -> impl Future<Output = Result<(), AgentRepoError>> + Send;

    fn grant(
        &self,
        audit: &AuditEntry,
        id: GrantId,
        agent: AgentId,
        grantee: Grantee,
        created_by: UserId,
    ) -> impl Future<Output = Result<(), AgentRepoError>> + Send;

    fn revoke_grant(
        &self,
        audit: &AuditEntry,
        agent: AgentId,
        id: GrantId,
    ) -> impl Future<Output = Result<(), AgentRepoError>> + Send;

    fn grants(
        &self,
        agent: AgentId,
    ) -> impl Future<Output = Result<Vec<AgentGrant>, AgentRepoError>> + Send;
}

/// Which addresses an outbound call may reach: public ones only, or also the private networks
/// the deployment lists for platform-administered targets. Link-local and cloud metadata
/// addresses are never reachable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetworkScope {
    PublicOnly,
    PrivateAllowed,
}

/// One request to a tenant-supplied address. It has no `Debug`: the url may carry a query
/// secret and the headers carry credentials.
pub struct OutboundCall {
    pub method: http::Method,
    pub url: Url,
    pub headers: Vec<(String, SecretValue)>,
    pub body: Option<Bytes>,
    pub timeout: Duration,
    pub max_body_bytes: usize,
    pub network: NetworkScope,
}

/// The status and the first `max_body_bytes` of the body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboundReply {
    pub status: u16,
    pub body: Bytes,
}

/// Why no reply came. No variant carries an address or a credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OutboundFailure {
    #[error("the destination is refused by the outbound policy")]
    Refused,
    #[error("the destination could not be reached")]
    Unreachable,
    #[error("the destination did not answer in time")]
    Timeout,
}

/// The outbound seam of the agent registry (kill switch, health check, discovery): every
/// connection passes the URL policy, redirects are answers and never followed.
pub trait AgentOutbound: Send + Sync {
    fn send<'a>(
        &'a self,
        call: &'a OutboundCall,
    ) -> BoxFuture<'a, Result<OutboundReply, OutboundFailure>>;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("database error: {0}")]
pub struct SearchModelError(pub String);

/// The embedding model an organization's skill and agent semantic search uses
/// (`organizations.skill_search_embedding_model`); `None` while it is not configured.
pub trait SearchModelSource: Send + Sync {
    fn embedding_model(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<Option<String>, SearchModelError>> + Send;
}

/// Where a skill's archive is kept: the blob and what the upload measured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillArchive {
    pub blob: litellm_domain::ids::BlobId,
    pub sha256: String,
    pub size: u64,
}

/// A stored skill (§8.23.4). `owner_org` is `None` for a global skill; `team` and
/// `owner_principal` are the scope of a skill an organization's member made.
#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub id: litellm_domain::ids::SkillId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub team: Option<TeamId>,
    pub owner_principal: Option<String>,
    pub display_title: Option<String>,
    pub description: Option<String>,
    pub instructions: Option<String>,
    pub public: bool,
    pub archive: Option<SkillArchive>,
    pub embedding: Option<Vec<f32>>,
    /// The model the stored vector was computed with.
    pub embedding_model: Option<String>,
    pub created_at: jiff::Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewSkill {
    pub org: OrgId,
    pub team: TeamId,
    pub owner_principal: String,
    pub name: String,
    pub display_title: Option<String>,
    pub description: Option<String>,
    pub instructions: Option<String>,
    pub archive: SkillArchive,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SkillRepoError {
    #[error("a skill of this organization already uses the name")]
    DuplicateName,
    #[error("the organization holds the most skills it may")]
    OrgFull,
    #[error("not found")]
    NotFound,
    #[error("database error: {0}")]
    Db(String),
}

pub trait SkillRepo: Send + Sync {
    /// Stores the skill unless the organization already holds `max_per_org` live skills; the
    /// count and the insert are one statement.
    fn create(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::SkillId,
        new: &NewSkill,
        max_per_org: usize,
    ) -> impl Future<Output = Result<Skill, SkillRepoError>> + Send;

    fn get(
        &self,
        id: litellm_domain::ids::SkillId,
    ) -> impl Future<Output = Result<Option<Skill>, SkillRepoError>> + Send;

    /// Every live skill of `org`.
    fn list_in_org(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<Vec<Skill>, SkillRepoError>> + Send;

    /// Soft-deletes the skill and returns what it held.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::SkillId,
    ) -> impl Future<Output = Result<Skill, SkillRepoError>> + Send;

    fn set_embedding(
        &self,
        id: litellm_domain::ids::SkillId,
        version: u64,
        model: &str,
        vector: &[f32],
    ) -> impl Future<Output = Result<(), SkillRepoError>> + Send;

    /// Sets whether the public index may list the skill; a missing skill is `NotFound`.
    fn set_public(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::SkillId,
        public: bool,
    ) -> impl Future<Output = Result<(), SkillRepoError>> + Send;

    /// The skills the public index lists, at most `limit`: public ones that are global or belong to
    /// the organization named `org` while it publishes an index. Without `org`, the global ones.
    fn public_index(
        &self,
        org: Option<&str>,
        limit: usize,
    ) -> impl Future<Output = Result<Vec<Skill>, SkillRepoError>> + Send;

    /// A skill, only when some public index lists it.
    fn listed(
        &self,
        id: litellm_domain::ids::SkillId,
    ) -> impl Future<Output = Result<Option<Skill>, SkillRepoError>> + Send;
}

/// Why a prompt template did not compile or render. No variant carries template or variable text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TemplateError {
    #[error("the template does not compile")]
    Syntax { line: Option<usize> },
    #[error("the template uses a variable that was not given")]
    MissingVariable,
    #[error("the template needs more instructions than allowed")]
    TooManyInstructions,
    #[error("the rendered text is longer than allowed")]
    OutputTooLong,
    #[error("the template could not be rendered")]
    Failed,
}

/// Compiles prompt templates when they are written and renders them for a request. An engine
/// reads no file and no process environment and bounds the work of one render.
pub trait TemplateEngine: Send + Sync {
    type Compiled: Send + Sync;

    fn compile(&self, src: &str) -> Result<Self::Compiled, TemplateError>;

    fn render(
        &self,
        template: &Self::Compiled,
        vars: &serde_json::Value,
    ) -> Result<String, TemplateError>;
}
