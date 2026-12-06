//! Platform resource persistence and the outbound seam of the agent registry (design §8.23.7).

use std::future::Future;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::{
    AgentId, ApiKeyId, CredentialId, EventId, GrantId, MemoryId, OrgId, ProjectId, RequestId,
    SandboxProfileId, SandboxToolId, SearchToolId, TeamId, UserId, WorkflowRunId,
};
use litellm_domain::platform::agent::record::{Agent, AgentSpec};
use litellm_domain::platform::traces::{
    AgentTraceSummary, SpanSummary, TraceCursor, TraceScope, TraceSummary, Window,
};
use litellm_domain::platform::workflow::RunStatus;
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
    /// The secrets could not be sealed because the data key is not wrapped by the active KEK.
    #[error("a key rotation is in progress")]
    KekRotating,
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

    /// Records a successful agent card discovery in the audit log: `origin` is the origin that
    /// served the card (never a path, query or user info), `org` the organization it was made for.
    fn record_discovery(
        &self,
        audit: &AuditEntry,
        org: Option<OrgId>,
        origin: &str,
        details: &serde_json::Value,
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

/// What the grants on agents say about one caller: the lists of its key and of its team (`None` is
/// the column NULL, unrestricted), and the agent a key of an agent identity acts as.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AgentGrantFacts {
    pub key: Option<Vec<AgentId>>,
    pub team: Option<Vec<AgentId>>,
    pub actor: Option<AgentId>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AgentGrantError {
    #[error("the key or the team of the caller does not exist")]
    Unknown,
    #[error("database error: {0}")]
    Db(String),
}

/// Reads the agent grants of a caller's key and team.
pub trait AgentGrants: Send + Sync {
    fn facts(
        &self,
        key: Option<ApiKeyId>,
        team: TeamId,
    ) -> BoxFuture<'_, Result<AgentGrantFacts, AgentGrantError>>;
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

/// A stored memory (§8.23.5). The value is ciphertext under the data key of `dek_team`, bound to
/// the row's organization and id.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredMemory {
    pub id: MemoryId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub user: Option<UserId>,
    pub key: String,
    pub value_ciphertext: Vec<u8>,
    pub dek_team: TeamId,
    pub metadata: serde_json::Value,
    pub created_by: Option<UserId>,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewMemory {
    pub id: MemoryId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub user: Option<UserId>,
    pub key: String,
    pub value_ciphertext: Vec<u8>,
    pub dek_team: TeamId,
    pub metadata: serde_json::Value,
    pub created_by: Option<UserId>,
}

/// Which rows of an organization a caller may see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryReach {
    Org,
    Own {
        user: Option<UserId>,
        teams: Vec<TeamId>,
    },
}

/// How a listing narrows by key. `Search` matches a key prefix or an exact memory id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryKeyFilter {
    Exact(String),
    Prefix(String),
    Search(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryQuery {
    pub reach: MemoryReach,
    pub key: Option<MemoryKeyFilter>,
    pub limit: u64,
    pub offset: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryPage {
    pub rows: Vec<StoredMemory>,
    pub total: u64,
}

/// What an update changes: `None` leaves the column as it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryChange<'a> {
    pub value_ciphertext: Option<&'a [u8]>,
    pub metadata: Option<&'a serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MemoryRepoError {
    #[error("the organization already has a memory with this key")]
    DuplicateKey,
    #[error("the team or user does not exist")]
    UnknownScope,
    #[error("not found")]
    NotFound,
    #[error("database error: {0}")]
    Db(String),
}

/// Memory persistence. Each write is one transaction with its audit entry.
pub trait MemoryRepo: Send + Sync {
    fn create(
        &self,
        audit: &AuditEntry,
        new: &NewMemory,
    ) -> impl Future<Output = Result<StoredMemory, MemoryRepoError>> + Send;

    /// The row of `org` with `key`, only when `reach` covers it.
    fn find(
        &self,
        org: OrgId,
        key: &str,
        reach: &MemoryReach,
    ) -> impl Future<Output = Result<Option<StoredMemory>, MemoryRepoError>> + Send;

    fn list(
        &self,
        org: OrgId,
        query: &MemoryQuery,
    ) -> impl Future<Output = Result<MemoryPage, MemoryRepoError>> + Send;

    fn update(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        id: MemoryId,
        change: &MemoryChange<'_>,
    ) -> impl Future<Output = Result<StoredMemory, MemoryRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        id: MemoryId,
    ) -> impl Future<Output = Result<(), MemoryRepoError>> + Send;

    /// Whether the user (a member of the organization or homed in it) and the team (one of the
    /// organization's) the caller names, when it names them, belong to `org`.
    fn scope_in_org(
        &self,
        org: OrgId,
        user: Option<UserId>,
        team: Option<TeamId>,
    ) -> impl Future<Output = Result<bool, MemoryRepoError>> + Send;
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

/// A prompt (§8.23.1). `owner_org` is `None` for a global prompt; `managed_by_seed` marks one the
/// seed import made, which the API does not change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub id: litellm_domain::ids::PromptId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub source_kind: litellm_domain::platform::prompt::template::SourceKind,
    pub description: Option<String>,
    pub managed_by_seed: bool,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PromptVersion {
    pub id: litellm_domain::ids::PromptVersionId,
    pub prompt: litellm_domain::ids::PromptId,
    pub environment: String,
    pub version_no: u32,
    pub template: litellm_domain::platform::prompt::template::PromptTemplate,
    pub content_hash: String,
    pub origin: litellm_domain::platform::prompt::template::VersionOrigin,
    pub created_by: Option<UserId>,
    pub created_at: jiff::Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewPrompt {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub source_kind: litellm_domain::platform::prompt::template::SourceKind,
    pub description: Option<String>,
    pub environment: String,
    pub template: litellm_domain::platform::prompt::template::PromptTemplate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewVersion<'a> {
    pub id: litellm_domain::ids::PromptVersionId,
    pub environment: &'a str,
    pub template: &'a litellm_domain::platform::prompt::template::PromptTemplate,
    pub created_by: Option<UserId>,
}

/// What a create did: stored a new prompt with its first version, or answered a retry with what
/// the key made.
#[derive(Debug, Clone, PartialEq)]
pub struct CreatedPrompt {
    pub prompt: Prompt,
    pub version: PromptVersion,
    pub replayed: bool,
}

/// A patch of one version: what its content hash was before and after, as the audit records them.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchedVersion {
    pub version: PromptVersion,
    pub hash_before: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PromptRepoError {
    #[error("not found")]
    NotFound,
    #[error("a prompt of this owner already uses the name")]
    DuplicateName,
    #[error("the prompt changed since it was read")]
    VersionConflict,
    #[error("the prompt is managed by the seed import")]
    SeedManaged,
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    #[error("database error: {0}")]
    Db(String),
}

/// Prompt persistence. Each write is one transaction that writes the rows, bumps the
/// configuration revision of the scope and records the audit entry with its outbox event. An audit
/// entry never carries template text, only content hashes.
pub trait PromptRepo: Send + Sync {
    fn create(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PromptId,
        version_id: litellm_domain::ids::PromptVersionId,
        new: &NewPrompt,
        created_by: Option<UserId>,
        idempotency: Option<&crate::idempotency::IdempotencyKey>,
    ) -> impl Future<Output = Result<CreatedPrompt, PromptRepoError>> + Send;

    /// Appends the next version of `environment` and returns it; the prompt must be at
    /// `expected_version`.
    fn append_version(
        &self,
        audit: &AuditEntry,
        prompt: litellm_domain::ids::PromptId,
        expected_version: u64,
        new: &NewVersion<'_>,
    ) -> impl Future<Output = Result<PromptVersion, PromptRepoError>> + Send;

    /// Rewrites one version in place: `version_no` of `environment`, the latest one of it when
    /// `None`.
    fn patch_version(
        &self,
        audit: &AuditEntry,
        prompt: litellm_domain::ids::PromptId,
        expected_version: u64,
        environment: &str,
        version_no: Option<u32>,
        template: &litellm_domain::platform::prompt::template::PromptTemplate,
    ) -> impl Future<Output = Result<PatchedVersion, PromptRepoError>> + Send;

    /// Soft-deletes the prompt, which hides every version; its grants go with it.
    fn soft_delete(
        &self,
        audit: &AuditEntry,
        prompt: litellm_domain::ids::PromptId,
    ) -> impl Future<Output = Result<(), PromptRepoError>> + Send;

    /// A live prompt; a deleted one is `None`.
    fn get(
        &self,
        id: litellm_domain::ids::PromptId,
    ) -> impl Future<Output = Result<Option<Prompt>, PromptRepoError>> + Send;

    fn list_all(&self) -> impl Future<Output = Result<Vec<Prompt>, PromptRepoError>> + Send;

    /// The organization of each live team among `teams`; a missing team is absent, so a caller never
    /// takes a team's role into an organization the team does not belong to.
    fn team_orgs(
        &self,
        teams: &[litellm_domain::ids::TeamId],
    ) -> impl Future<
        Output = Result<
            std::collections::BTreeMap<litellm_domain::ids::TeamId, OrgId>,
            PromptRepoError,
        >,
    > + Send;

    /// The organization and team of each live project among `projects`; a missing or deleted
    /// project is absent, so a project role never reaches into a team it is not in.
    fn project_scopes(
        &self,
        projects: &[litellm_domain::ids::ProjectId],
    ) -> impl Future<
        Output = Result<
            std::collections::BTreeMap<
                litellm_domain::ids::ProjectId,
                (OrgId, litellm_domain::ids::TeamId),
            >,
            PromptRepoError,
        >,
    > + Send;

    /// The live prompts owned by `scope.org` and the global ones granted to its organization, team
    /// or project.
    fn list_visible(
        &self,
        scope: AgentScope,
    ) -> impl Future<Output = Result<Vec<Prompt>, PromptRepoError>> + Send;

    /// Every version of the prompt, by environment and version number.
    fn versions(
        &self,
        prompt: litellm_domain::ids::PromptId,
    ) -> impl Future<Output = Result<Vec<PromptVersion>, PromptRepoError>> + Send;

    /// The prompt `name` a caller of `scope` may reference (the organization's own, else a global one
    /// granted to its organization, team or project), whether or not it has a version yet.
    fn visible_prompt(
        &self,
        scope: AgentScope,
        name: &str,
    ) -> impl Future<Output = Result<Option<Prompt>, PromptRepoError>> + Send;

    /// The prompt `name` a caller of `scope` may reference, with the version a request for
    /// `environment` and `version` is served from (chosen by `domain::platform::prompt::select`):
    /// the organization's own prompt, else a global one granted to its organization, team or
    /// project. A prompt of another organization does not exist for the caller.
    fn resolve_visible(
        &self,
        scope: AgentScope,
        name: &str,
        environment: Option<&str>,
        version: Option<u32>,
    ) -> impl Future<Output = Result<Option<(Prompt, PromptVersion)>, PromptRepoError>> + Send;
}

/// The prompts a team is bound to and the organization it belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamBinding {
    pub org: OrgId,
    pub allowed_prompts: Vec<String>,
}

/// Persistence of the prompt names a team may reference. A write is one transaction that updates
/// the team, bumps the organization's configuration revision and records the audit entry, whose
/// details hold content hashes of the lists and never the names.
pub trait PromptBindingRepo: Send + Sync {
    /// A live team's binding.
    fn team_binding(
        &self,
        team: litellm_domain::ids::TeamId,
    ) -> impl Future<Output = Result<Option<TeamBinding>, PromptRepoError>> + Send;

    /// Replaces the binding of `team` when it still equals `before`; another list is
    /// `VersionConflict`.
    fn set_team_binding(
        &self,
        audit: &AuditEntry,
        team: litellm_domain::ids::TeamId,
        before: &[String],
        after: &[String],
    ) -> impl Future<Output = Result<(), PromptRepoError>> + Send;
}

/// The bounds of one fetch from an external prompt source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchLimits {
    pub timeout: Duration,
    pub max_bytes: usize,
}

/// One file to read from an external prompt source. It has no `Debug`: the token is a credential.
pub struct SourceRequest<'a> {
    pub config: &'a litellm_domain::platform::prompt::source::SourceConfig,
    pub reference: &'a str,
    pub token: Option<&'a SecretValue>,
    pub network: NetworkScope,
    pub limits: FetchLimits,
}

/// Why no text came back. No variant carries an address, a credential or a body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SourceError {
    #[error("the file does not exist at this ref")]
    NotFound,
    #[error("the destination is refused by the outbound policy")]
    Refused,
    #[error("the source did not answer")]
    Unavailable,
    #[error("the file is larger than allowed")]
    TooLarge,
    #[error("the answer is not a usable prompt template")]
    NotTemplate,
}

/// Reads one prompt from a repository host or a prompt service. Every connection passes the URL policy and a
/// redirect is an answer, never followed.
pub trait PromptSource: Send + Sync {
    fn fetch<'a>(
        &'a self,
        request: &'a SourceRequest<'a>,
    ) -> BoxFuture<
        'a,
        Result<litellm_domain::platform::prompt::template::PromptTemplate, SourceError>,
    >;
}

/// A prompt whose versions come from an external source, with where it reads them from.
#[derive(Debug, Clone, PartialEq)]
pub struct SourcedPrompt {
    pub prompt: Prompt,
    pub config: serde_json::Value,
    pub credential: Option<litellm_domain::ids::CredentialId>,
    pub tracked_refs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewSourcedPrompt {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub source_kind: litellm_domain::platform::prompt::template::SourceKind,
    pub description: Option<String>,
    pub config: serde_json::Value,
    pub credential: Option<litellm_domain::ids::CredentialId>,
    pub tracked_refs: Vec<String>,
}

/// What recording a fetched version did: stored a new one, or found the latest version of the ref
/// already holding the same content.
#[derive(Debug, Clone, PartialEq)]
pub enum SourcedWrite {
    Inserted(PromptVersion),
    Unchanged(PromptVersion),
}

pub trait PromptSourceRepo: Send + Sync {
    /// Stores a prompt with no version yet; its versions come from the source.
    fn create_sourced(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PromptId,
        new: &NewSourcedPrompt,
    ) -> impl Future<Output = Result<Prompt, PromptRepoError>> + Send;

    fn sourced(
        &self,
        id: litellm_domain::ids::PromptId,
    ) -> impl Future<Output = Result<Option<SourcedPrompt>, PromptRepoError>> + Send;

    /// Every live prompt that has a source.
    fn all_sourced(
        &self,
    ) -> impl Future<Output = Result<Vec<SourcedPrompt>, PromptRepoError>> + Send;

    /// The newest version of `prompt` that was read at `source_ref` into `environment`.
    fn version_for_ref(
        &self,
        prompt: litellm_domain::ids::PromptId,
        environment: &str,
        source_ref: &str,
    ) -> impl Future<Output = Result<Option<PromptVersion>, PromptRepoError>> + Send;

    /// Stores `template` as the next version of `environment` unless the newest version read at
    /// `source_ref` already has its content hash.
    fn record_sourced_version(
        &self,
        audit: &AuditEntry,
        prompt: litellm_domain::ids::PromptId,
        version_id: litellm_domain::ids::PromptVersionId,
        placement: SourcedPlacement<'_>,
        template: &litellm_domain::platform::prompt::template::PromptTemplate,
    ) -> impl Future<Output = Result<SourcedWrite, PromptRepoError>> + Send;
}

/// The result of one sync of an external-source prompt: its tracked refs as a whole. `cause` is a
/// word of a fixed vocabulary (never the text a source answered with) and is `Some` exactly when
/// `failed_refs` is not zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSyncRun {
    pub prompt: litellm_domain::ids::PromptId,
    pub started_at: jiff::Timestamp,
    pub finished_at: jiff::Timestamp,
    pub refs: u32,
    pub failed_refs: u32,
    pub cause: Option<&'static str>,
}

/// What the last sync of a prompt did, with the time of the last one that fully succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSyncState {
    pub started_at: jiff::Timestamp,
    pub finished_at: jiff::Timestamp,
    pub refs: u32,
    pub failed_refs: u32,
    pub error_summary: Option<String>,
    pub last_success_at: Option<jiff::Timestamp>,
}

/// The last sync of one external-source prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSyncStanding {
    pub prompt: litellm_domain::ids::PromptId,
    pub state: PromptSyncState,
}

pub trait PromptSyncRepo: Send + Sync {
    /// Keeps `run` as the last sync of its prompt, fenced by the lease of the sync job.
    fn record_run(
        &self,
        lease: &crate::jobs::LeaderLease,
        run: &PromptSyncRun,
    ) -> impl Future<Output = Result<(), crate::jobs::JobError>> + Send;

    /// The last sync of each of `prompts` that has run, in no particular order.
    fn standings(
        &self,
        prompts: &[litellm_domain::ids::PromptId],
    ) -> impl Future<Output = Result<Vec<PromptSyncStanding>, PromptRepoError>> + Send;
}

/// Where a fetched version goes and how it got there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourcedPlacement<'a> {
    pub environment: &'a str,
    pub source_ref: &'a str,
    pub origin: litellm_domain::platform::prompt::template::VersionOrigin,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyRepoError {
    #[error("a stored policy cannot be decoded")]
    Corrupt,
    #[error("database error: {0}")]
    Db(String),
}

/// Policy versions by id. The request path reads production versions from the configuration
/// snapshot; this reads the draft and published versions a caller that may test policies names.
pub trait PolicyRepo: Send + Sync {
    /// One live version of a policy, whatever its status.
    fn version(
        &self,
        id: litellm_domain::ids::PolicyId,
    ) -> impl Future<Output = Result<Option<crate::config::PolicyRow>, PolicyRepoError>> + Send;
}

/// A stored policy version as the admin API shows it: the decoded row with the text columns the
/// request path does not read.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyRecord {
    pub row: crate::config::PolicyRow,
    pub description: Option<String>,
    /// Imported from the configuration file: the API does not change it.
    pub managed_by_seed: bool,
    pub parent_version: Option<litellm_domain::ids::PolicyId>,
    pub condition: Option<serde_json::Value>,
    pub pipeline: Option<serde_json::Value>,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
}

/// What a new draft version of a policy holds.
#[derive(Debug, Clone, PartialEq)]
pub struct NewPolicyVersion {
    pub id: litellm_domain::ids::PolicyId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub inherit: Option<String>,
    pub description: Option<String>,
    pub add: Vec<String>,
    pub remove: Vec<String>,
    pub condition: Option<serde_json::Value>,
    pub pipeline: Option<serde_json::Value>,
}

/// The fields of a draft that a patch replaces.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftChange {
    pub inherit: Option<Option<String>>,
    pub description: Option<Option<String>>,
    pub add: Option<Vec<String>>,
    pub remove: Option<Vec<String>>,
    pub condition: Option<Option<serde_json::Value>>,
    pub pipeline: Option<Option<serde_json::Value>>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyAdminError {
    #[error("not found")]
    NotFound,
    #[error("the policy changed since it was read")]
    VersionConflict,
    #[error("only a draft can be edited")]
    NotDraft,
    #[error("{0}")]
    Transition(litellm_domain::platform::policy::state::IllegalTransition),
    #[error("a production version cannot be deleted")]
    ProductionDelete,
    #[error("the policy is managed by the seed import")]
    SeedManaged,
    #[error("a stored policy cannot be decoded")]
    Corrupt,
    #[error("database error: {0}")]
    Db(String),
}

/// A stored attachment with its id and version.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachmentRecord {
    pub id: litellm_domain::ids::PolicyAttachmentId,
    pub row: crate::config::PolicyAttachmentRow,
    pub version: u64,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewAttachment {
    pub id: litellm_domain::ids::PolicyAttachmentId,
    pub row: crate::config::PolicyAttachmentRow,
}

/// One combination of what the requests of a period carried and how many there were.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestShape {
    pub org: OrgId,
    pub team_id: TeamId,
    pub team_alias: String,
    pub key_id: Option<litellm_domain::ids::ApiKeyId>,
    pub key_alias: Option<String>,
    pub model: Option<String>,
    pub tags: Vec<String>,
    pub requests: u64,
}

/// Policy versions and attachments for the management API. A write is one transaction that writes
/// the row, bumps the configuration revision of its scope and records the audit entry, whose
/// details hold hashes and counts only.
pub trait PolicyAdminRepo: Send + Sync {
    /// Every live version a caller that reaches `orgs` may see (gateway-wide ones included);
    /// `None` is every organization.
    fn list(
        &self,
        orgs: Option<&[OrgId]>,
    ) -> impl Future<Output = Result<Vec<PolicyRecord>, PolicyAdminError>> + Send;

    fn get(
        &self,
        id: litellm_domain::ids::PolicyId,
    ) -> impl Future<Output = Result<Option<PolicyRecord>, PolicyAdminError>> + Send;

    /// A new draft numbered after the newest version of the policy.
    fn create_version(
        &self,
        audit: &AuditEntry,
        new: &NewPolicyVersion,
    ) -> impl Future<Output = Result<PolicyRecord, PolicyAdminError>> + Send;

    fn update_draft(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PolicyId,
        expected: u64,
        change: &DraftChange,
    ) -> impl Future<Output = Result<PolicyRecord, PolicyAdminError>> + Send;

    /// Moves a version to `to` by the status machine. Promoting to production demotes the current
    /// production version of the policy in the same transaction.
    fn set_status(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PolicyId,
        expected: u64,
        to: litellm_domain::platform::policy::state::PolicyStatus,
    ) -> impl Future<Output = Result<PolicyRecord, PolicyAdminError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PolicyId,
    ) -> impl Future<Output = Result<(), PolicyAdminError>> + Send;

    /// Deletes every live version of the policy `id` belongs to (same owner, same name) in one
    /// transaction with one audit entry, and returns how many went. The whole delete is refused
    /// when one of the versions is in production or is managed by the seed import.
    fn delete_versions(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PolicyId,
    ) -> impl Future<Output = Result<u32, PolicyAdminError>> + Send;

    fn attachments(
        &self,
        orgs: Option<&[OrgId]>,
    ) -> impl Future<Output = Result<Vec<AttachmentRecord>, PolicyAdminError>> + Send;

    fn attachment(
        &self,
        id: litellm_domain::ids::PolicyAttachmentId,
    ) -> impl Future<Output = Result<Option<AttachmentRecord>, PolicyAdminError>> + Send;

    fn create_attachment(
        &self,
        audit: &AuditEntry,
        new: &NewAttachment,
    ) -> impl Future<Output = Result<AttachmentRecord, PolicyAdminError>> + Send;

    fn update_attachment(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PolicyAttachmentId,
        expected: u64,
        row: &crate::config::PolicyAttachmentRow,
    ) -> impl Future<Output = Result<AttachmentRecord, PolicyAdminError>> + Send;

    fn delete_attachment(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::PolicyAttachmentId,
    ) -> impl Future<Output = Result<(), PolicyAdminError>> + Send;

    /// The distinct shapes of the requests of the last `days` days in `orgs`, at most `limit`.
    fn request_shapes(
        &self,
        orgs: Option<&[OrgId]>,
        days: u32,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<RequestShape>, PolicyAdminError>> + Send;

    /// How many entities of `orgs` have policies attached directly (users count only when `orgs`
    /// is `None`, since a user belongs to no organization).
    fn direct_counts(
        &self,
        orgs: Option<&[OrgId]>,
    ) -> impl Future<Output = Result<DirectCounts, PolicyAdminError>> + Send;

    /// Whether the organization and team have a live guardrail named `name` visible to them.
    fn guardrail_exists(
        &self,
        owner: Option<OrgId>,
        name: &str,
    ) -> impl Future<Output = Result<bool, PolicyAdminError>> + Send;
}

/// How many entities have policies attached directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DirectCounts {
    pub keys: u64,
    pub teams: u64,
    pub projects: u64,
    pub users: u64,
}

/// What an entity a policy can be attached to is, with its organization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyHolder {
    Team(TeamId),
    Project(ProjectId),
    User(UserId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HolderBinding {
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub policies: Vec<String>,
}

/// The policies attached directly to a team, project or user. A write is one transaction that
/// updates the entity, bumps the configuration revision and records an audit entry with hashes.
pub trait PolicyBindingRepo: Send + Sync {
    fn binding(
        &self,
        holder: PolicyHolder,
    ) -> impl Future<Output = Result<Option<HolderBinding>, PolicyAdminError>> + Send;

    fn set_binding(
        &self,
        audit: &AuditEntry,
        holder: PolicyHolder,
        before: &[String],
        after: &[String],
    ) -> impl Future<Output = Result<(), PolicyAdminError>> + Send;
}

/// Which runs of an organization a caller may see: all of them, or the runs it owns and those of
/// the teams it administers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkflowReach {
    Org,
    Own { owner: String, teams: Vec<TeamId> },
}

/// The runs a management caller may read, from its visible scope: every run, the runs of these
/// organizations or teams, the runs this owner (`user:<id>`) holds in these teams only (own-object
/// access is limited to the teams whose grants allow it, like the request log), and the runs held
/// by this principal text whatever the team (a key that reads no administrative scope sees what
/// it started itself). A row is visible when any part covers it; a value with no part covers
/// nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkflowVisible {
    pub platform: bool,
    pub orgs: Vec<OrgId>,
    pub teams: Vec<TeamId>,
    pub own: Option<(String, Vec<TeamId>)>,
    pub principal: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredWorkflowRun {
    pub id: WorkflowRunId,
    pub org: OrgId,
    pub team: TeamId,
    pub owner_principal: String,
    pub session_id: String,
    pub workflow_type: String,
    pub status: String,
    pub input: Option<serde_json::Value>,
    pub output: Option<serde_json::Value>,
    pub metadata: Option<serde_json::Value>,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewWorkflowRun {
    pub id: WorkflowRunId,
    pub org: OrgId,
    pub team: TeamId,
    pub owner_principal: String,
    pub session_id: String,
    pub workflow_type: String,
    pub input: Option<serde_json::Value>,
    pub metadata: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowRunQuery {
    pub reach: WorkflowReach,
    pub workflow_type: Option<String>,
    pub statuses: Vec<String>,
    pub limit: u64,
}

/// What a patch of a run changes: `None` leaves the column as it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkflowRunChange<'a> {
    pub status: Option<RunStatus>,
    pub output: Option<&'a serde_json::Value>,
    pub metadata: Option<&'a serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredWorkflowEvent {
    pub id: EventId,
    pub run: WorkflowRunId,
    pub event_type: String,
    pub step_name: String,
    pub sequence: u64,
    pub data: Option<serde_json::Value>,
    pub created_at: jiff::Timestamp,
}

/// An event to append, with the status it sets on its run.
#[derive(Debug, Clone, PartialEq)]
pub struct NewWorkflowEvent<'a> {
    pub id: EventId,
    pub event_type: &'a str,
    pub step_name: &'a str,
    pub data: Option<&'a serde_json::Value>,
    pub status: Option<RunStatus>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredWorkflowMessage {
    pub id: EventId,
    pub run: WorkflowRunId,
    pub role: String,
    pub content: String,
    pub sequence: u64,
    pub session_id: Option<String>,
    pub created_at: jiff::Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewWorkflowMessage<'a> {
    pub id: EventId,
    pub role: &'a str,
    pub content: &'a str,
    pub session_id: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WorkflowRepoError {
    #[error("not found")]
    NotFound,
    #[error("the team does not exist")]
    UnknownScope,
    #[error("database error: {0}")]
    Db(String),
}

/// Workflow run persistence. Creating and patching a run is one transaction with its audit entry.
/// Appending an event or a message takes the run's row lock, so sequence numbers are dense and
/// increase by one, and an event and the status it sets on its run commit together.
pub trait WorkflowRepo: Send + Sync {
    fn create_run(
        &self,
        audit: &AuditEntry,
        new: &NewWorkflowRun,
    ) -> impl Future<Output = Result<StoredWorkflowRun, WorkflowRepoError>> + Send;

    /// The run of `org`, only when `reach` covers it.
    fn find_run(
        &self,
        org: OrgId,
        id: WorkflowRunId,
        reach: &WorkflowReach,
    ) -> impl Future<Output = Result<Option<StoredWorkflowRun>, WorkflowRepoError>> + Send;

    /// The newest runs first.
    fn list_runs(
        &self,
        org: OrgId,
        query: &WorkflowRunQuery,
    ) -> impl Future<Output = Result<Vec<StoredWorkflowRun>, WorkflowRepoError>> + Send;

    /// The run, in any organization, only when `visible` covers it.
    fn find_visible_run(
        &self,
        id: WorkflowRunId,
        visible: &WorkflowVisible,
    ) -> impl Future<Output = Result<Option<StoredWorkflowRun>, WorkflowRepoError>> + Send;

    /// The newest runs `visible` covers first; `statuses` empty matches every status.
    fn list_visible_runs(
        &self,
        visible: &WorkflowVisible,
        workflow_type: Option<&str>,
        statuses: &[String],
        limit: u64,
    ) -> impl Future<Output = Result<Vec<StoredWorkflowRun>, WorkflowRepoError>> + Send;

    fn update_run(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        id: WorkflowRunId,
        change: &WorkflowRunChange<'_>,
    ) -> impl Future<Output = Result<StoredWorkflowRun, WorkflowRepoError>> + Send;

    fn append_event(
        &self,
        org: OrgId,
        run: WorkflowRunId,
        new: &NewWorkflowEvent<'_>,
    ) -> impl Future<Output = Result<StoredWorkflowEvent, WorkflowRepoError>> + Send;

    /// The oldest events first.
    fn list_events(
        &self,
        run: WorkflowRunId,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<StoredWorkflowEvent>, WorkflowRepoError>> + Send;

    fn latest_event(
        &self,
        run: WorkflowRunId,
    ) -> impl Future<Output = Result<Option<StoredWorkflowEvent>, WorkflowRepoError>> + Send;

    fn append_message(
        &self,
        org: OrgId,
        run: WorkflowRunId,
        new: &NewWorkflowMessage<'_>,
    ) -> impl Future<Output = Result<StoredWorkflowMessage, WorkflowRepoError>> + Send;

    /// The oldest messages first.
    fn list_messages(
        &self,
        run: WorkflowRunId,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<StoredWorkflowMessage>, WorkflowRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SandboxRepoError {
    #[error("not found")]
    NotFound,
    #[error("a sandbox resource of this owner already uses the name")]
    DuplicateName,
    #[error("the resource changed since it was read")]
    VersionConflict,
    #[error("a referenced row does not exist")]
    DanglingReference,
    #[error("the profile is derived from, or used by, another resource")]
    InUse,
    #[error("a derived profile would no longer tighten its parent: {0}")]
    NotTightening(litellm_domain::sandbox::profile::DeriveError),
    #[error("a tool runs on the backend of its profile")]
    BackendMismatch,
    #[error("a stored price override is not readable")]
    PriceOverride,
    #[error("database error: {0}")]
    Db(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSandboxProfile {
    pub id: SandboxProfileId,
    pub owner_org: Option<OrgId>,
    pub parent: Option<SandboxProfileId>,
    pub name: String,
    pub profile: litellm_domain::sandbox::profile::SandboxProfile,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
    /// The stored row states no price: it was written before prices were required (ruling 94)
    /// and published at 0, so `profile.price` reads 0 and the profile must be repriced.
    pub price_unstated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewSandboxProfile {
    pub id: SandboxProfileId,
    pub owner_org: Option<OrgId>,
    pub parent: Option<SandboxProfileId>,
    pub name: String,
    pub profile: litellm_domain::sandbox::profile::SandboxProfile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxProfileGrant {
    pub id: GrantId,
    pub grantee: Grantee,
    pub org: OrgId,
}

/// The price a session is admitted with: the revision of the price overrides in force at
/// admission and the profile's price in it. Later price changes publish later revisions and leave
/// this one readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmittedSandboxPrice {
    pub revision: u64,
    pub price: litellm_domain::sandbox::profile::SandboxPrice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSandboxTool {
    pub id: SandboxToolId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub backend: litellm_domain::sandbox::profile::Backend,
    pub profile: SandboxProfileId,
    pub config: serde_json::Map<String, serde_json::Value>,
    pub enabled: bool,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewSandboxTool {
    pub id: SandboxToolId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub backend: litellm_domain::sandbox::profile::Backend,
    pub profile: SandboxProfileId,
    pub config: serde_json::Map<String, serde_json::Value>,
    pub enabled: bool,
}

/// Sandbox profiles, their grants and the `code_interpreter` tools. A write is one transaction
/// that writes the row, bumps the configuration revision of its scope, records the audit entry
/// with its outbox event and, when a price changes, publishes the next price override revision.
pub trait SandboxProfileRepo: Send + Sync {
    /// Under the parent's row lock, so a derived profile is checked against the parent it is
    /// written under.
    fn create(
        &self,
        audit: &AuditEntry,
        new: &NewSandboxProfile,
    ) -> impl Future<Output = Result<StoredSandboxProfile, SandboxRepoError>> + Send;

    fn get(
        &self,
        id: SandboxProfileId,
    ) -> impl Future<Output = Result<Option<StoredSandboxProfile>, SandboxRepoError>> + Send;

    fn list_all(
        &self,
    ) -> impl Future<Output = Result<Vec<StoredSandboxProfile>, SandboxRepoError>> + Send;

    /// The organization's own profiles and the global ones granted to its organization, team or
    /// project.
    fn list_visible(
        &self,
        scope: AgentScope,
    ) -> impl Future<Output = Result<Vec<StoredSandboxProfile>, SandboxRepoError>> + Send;

    /// Replaces the settings of `id` at `expected_version`. Every live derived profile is checked
    /// against the new settings under the same lock, and the update is refused when one would no
    /// longer tighten them.
    fn update(
        &self,
        audit: &AuditEntry,
        id: SandboxProfileId,
        expected_version: u64,
        profile: &litellm_domain::sandbox::profile::SandboxProfile,
    ) -> impl Future<Output = Result<u64, SandboxRepoError>> + Send;

    /// Soft-deletes `id` with its grants. A profile with live derived profiles or tools is
    /// `InUse`.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: SandboxProfileId,
    ) -> impl Future<Output = Result<(), SandboxRepoError>> + Send;

    fn grant(
        &self,
        audit: &AuditEntry,
        id: GrantId,
        profile: SandboxProfileId,
        grantee: Grantee,
        created_by: UserId,
    ) -> impl Future<Output = Result<(), SandboxRepoError>> + Send;

    fn revoke_grant(
        &self,
        audit: &AuditEntry,
        profile: SandboxProfileId,
        id: GrantId,
    ) -> impl Future<Output = Result<(), SandboxRepoError>> + Send;

    fn grants(
        &self,
        profile: SandboxProfileId,
    ) -> impl Future<Output = Result<Vec<SandboxProfileGrant>, SandboxRepoError>> + Send;

    /// The profile's price in the newest price override revision.
    fn admitted_price(
        &self,
        profile: SandboxProfileId,
    ) -> impl Future<Output = Result<AdmittedSandboxPrice, SandboxRepoError>> + Send;

    /// The profile's price in `revision`, as the price a session admitted under it keeps.
    fn price_at(
        &self,
        revision: u64,
        profile: SandboxProfileId,
    ) -> impl Future<Output = Result<AdmittedSandboxPrice, SandboxRepoError>> + Send;

    fn create_tool(
        &self,
        audit: &AuditEntry,
        new: &NewSandboxTool,
    ) -> impl Future<Output = Result<StoredSandboxTool, SandboxRepoError>> + Send;

    fn get_tool(
        &self,
        id: SandboxToolId,
    ) -> impl Future<Output = Result<Option<StoredSandboxTool>, SandboxRepoError>> + Send;

    fn list_tools_all(
        &self,
    ) -> impl Future<Output = Result<Vec<StoredSandboxTool>, SandboxRepoError>> + Send;

    /// The organization's own tools and the global ones whose profile is granted to it.
    fn list_tools_visible(
        &self,
        scope: AgentScope,
    ) -> impl Future<Output = Result<Vec<StoredSandboxTool>, SandboxRepoError>> + Send;

    fn update_tool(
        &self,
        audit: &AuditEntry,
        id: SandboxToolId,
        expected_version: u64,
        config: &serde_json::Map<String, serde_json::Value>,
        enabled: bool,
    ) -> impl Future<Output = Result<u64, SandboxRepoError>> + Send;

    fn delete_tool(
        &self,
        audit: &AuditEntry,
        id: SandboxToolId,
    ) -> impl Future<Output = Result<(), SandboxRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SearchRepoError {
    #[error("not found")]
    NotFound,
    #[error("a search tool of this owner already uses the name")]
    DuplicateName,
    #[error("the search tool changed since it was read")]
    VersionConflict,
    #[error("a referenced row does not exist")]
    DanglingReference,
    #[error("the credential cannot be used by this tool")]
    CredentialNotUsable,
    #[error(transparent)]
    Fallbacks(litellm_domain::platform::search::FallbacksInvalid),
    #[error("database error: {0}")]
    Db(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSearchTool {
    pub id: SearchToolId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub provider: String,
    pub credential: Option<CredentialId>,
    pub params: serde_json::Map<String, serde_json::Value>,
    pub info: serde_json::Map<String, serde_json::Value>,
    /// Names of tools of the same owner tried in order after a failure proven unbilled.
    pub fallbacks: Vec<String>,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewSearchTool {
    pub id: SearchToolId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub provider: String,
    pub credential: Option<CredentialId>,
    pub params: serde_json::Map<String, serde_json::Value>,
    pub info: serde_json::Map<String, serde_json::Value>,
    pub fallbacks: Vec<String>,
}

/// The mutable settings of a search tool; its name and owner never change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchToolSettings {
    pub provider: String,
    pub credential: Option<CredentialId>,
    pub params: serde_json::Map<String, serde_json::Value>,
    pub info: serde_json::Map<String, serde_json::Value>,
    pub fallbacks: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchToolGrant {
    pub id: GrantId,
    pub grantee: Grantee,
    pub org: OrgId,
}

/// Search tools and their grants. A write is one transaction that writes the row, bumps the
/// configuration revision of its scope and records the audit entry with its outbox event. A tool
/// of an organization may use only a credential of that organization, a global tool only a
/// platform credential, and the credential must allow the tool's provider. A create or update
/// locks the owner's live tools and refuses fallbacks that name none of them or close a cycle
/// (`Fallbacks`); the list checks that need no rows (length, self, duplicates) are the caller's.
pub trait SearchToolRepo: Send + Sync {
    fn create(
        &self,
        audit: &AuditEntry,
        new: &NewSearchTool,
    ) -> impl Future<Output = Result<StoredSearchTool, SearchRepoError>> + Send;

    fn get(
        &self,
        id: SearchToolId,
    ) -> impl Future<Output = Result<Option<StoredSearchTool>, SearchRepoError>> + Send;

    fn list_all(
        &self,
    ) -> impl Future<Output = Result<Vec<StoredSearchTool>, SearchRepoError>> + Send;

    /// The organization's own tools and the global ones granted to its organization, team or
    /// project.
    fn list_visible(
        &self,
        scope: AgentScope,
    ) -> impl Future<Output = Result<Vec<StoredSearchTool>, SearchRepoError>> + Send;

    /// The tools the live teams `teams` can see: each team organization's own tools and the
    /// global ones granted to that organization or to the team itself. A team that is unknown or
    /// deleted sees nothing.
    fn list_visible_to_teams(
        &self,
        teams: &[TeamId],
    ) -> impl Future<Output = Result<Vec<StoredSearchTool>, SearchRepoError>> + Send;

    fn update(
        &self,
        audit: &AuditEntry,
        id: SearchToolId,
        expected_version: u64,
        settings: &SearchToolSettings,
    ) -> impl Future<Output = Result<u64, SearchRepoError>> + Send;

    /// Soft-deletes `id` with its grants.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: SearchToolId,
    ) -> impl Future<Output = Result<(), SearchRepoError>> + Send;

    fn grant(
        &self,
        audit: &AuditEntry,
        id: GrantId,
        tool: SearchToolId,
        grantee: Grantee,
        created_by: UserId,
    ) -> impl Future<Output = Result<(), SearchRepoError>> + Send;

    fn revoke_grant(
        &self,
        audit: &AuditEntry,
        tool: SearchToolId,
        id: GrantId,
    ) -> impl Future<Output = Result<(), SearchRepoError>> + Send;

    fn grants(
        &self,
        tool: SearchToolId,
    ) -> impl Future<Output = Result<Vec<SearchToolGrant>, SearchRepoError>> + Send;
}

/// The search tools one team, project or user lists, with the entity's organization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HolderAllowance {
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub tools: Vec<String>,
}

/// The search tool lists of teams, projects and users and the organization switch that makes
/// every layer list its tools (§8.23.9). A write is one transaction that updates the row, bumps
/// the configuration revision and records an audit entry with hashes.
pub trait SearchAllowanceRepo: Send + Sync {
    fn allowance(
        &self,
        holder: PolicyHolder,
    ) -> impl Future<Output = Result<Option<HolderAllowance>, SearchRepoError>> + Send;

    /// Replaces the list of `holder` when it still equals `before`; another list is
    /// `VersionConflict`.
    fn set_allowance(
        &self,
        audit: &AuditEntry,
        holder: PolicyHolder,
        before: &[String],
        after: &[String],
    ) -> impl Future<Output = Result<(), SearchRepoError>> + Send;

    fn deny_by_default(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<Option<bool>, SearchRepoError>> + Send;

    fn set_deny_by_default(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        value: bool,
    ) -> impl Future<Output = Result<(), SearchRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HarnessRepoError {
    #[error("not found")]
    NotFound,
    #[error("the session cannot take this event: {0}")]
    InvalidTransition(litellm_domain::state::InvalidTransition),
    #[error("a referenced row does not exist")]
    DanglingReference,
    #[error("the session key could not be written: {0}")]
    Key(String),
    #[error("database error: {0}")]
    Db(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewHarnessSession {
    pub id: litellm_domain::ids::HarnessSessionId,
    pub org: OrgId,
    pub team: TeamId,
    pub owner_principal: String,
    pub parent_key: litellm_domain::ids::ApiKeyId,
    pub harness: litellm_domain::sandbox::harness::Harness,
    pub profile: SandboxProfileId,
    pub model_group: Option<litellm_domain::ids::ModelGroupId>,
    pub runner_id: String,
    pub expires_at: jiff::Timestamp,
    /// The lifetime the session was reserved for (ruling 134).
    pub max_session_seconds: u32,
    pub billing: SessionBillingState,
}

/// The ledger operation that holds a session's reservation: the one operation of the turn that
/// is next to settle, with what its settlement must be priced under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionBillingState {
    pub op: litellm_domain::ids::OperationId,
    pub event_at: jiff::Timestamp,
    /// The instant the operation was priced at; `None` for one admitted before it was recorded.
    pub priced_at: Option<jiff::Timestamp>,
    pub price_version: litellm_domain::cost::version::PriceVersion,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredHarnessSession {
    pub id: litellm_domain::ids::HarnessSessionId,
    pub org: OrgId,
    pub team: TeamId,
    pub owner_principal: String,
    pub parent_key: Option<litellm_domain::ids::ApiKeyId>,
    pub session_key: Option<litellm_domain::ids::ApiKeyId>,
    pub harness: litellm_domain::sandbox::harness::Harness,
    pub profile: SandboxProfileId,
    pub status: litellm_domain::sandbox::session::HarnessSessionState,
    pub native_session_id: Option<String>,
    pub runner_id: Option<String>,
    pub workspace_ref: Option<String>,
    pub created_at: jiff::Timestamp,
    pub expires_at: jiff::Timestamp,
    pub last_turn_at: Option<jiff::Timestamp>,
    pub heartbeat_at: Option<jiff::Timestamp>,
    pub turn_started_at: Option<jiff::Timestamp>,
    /// The session's lifetime as reserved and sent to the runner: the profile's
    /// `max_session_seconds`, or the client's narrower `timeout_s` (ruling 134).
    pub max_session_seconds: u32,
    pub billed_turns: u32,
    pub billed_seconds: u64,
    pub billing: Option<SessionBillingState>,
}

/// The models and harnesses the parent key, its team and its project authorize, as stored.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParentGrants {
    pub key_models: Vec<String>,
    pub key_harnesses: Vec<String>,
    pub team_harnesses: Vec<String>,
    /// The parent key is itself a session key, which may not start sessions.
    pub session_key: bool,
}

/// A session the reaper must end, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DueSession {
    pub id: litellm_domain::ids::HarnessSessionId,
    pub event: litellm_domain::sandbox::session::SessionEvent,
}

/// How many harness sessions are in each state, for the scrape-time gauge.
pub trait HarnessSessionStats: Send + Sync {
    /// Every state with at least one session, with its count.
    fn state_counts(
        &self,
    ) -> impl Future<
        Output = Result<
            Vec<(litellm_domain::sandbox::session::HarnessSessionState, u64)>,
            HarnessRepoError,
        >,
    > + Send;
}

/// Harness sessions and their callback keys. A session and the key it runs under are written in
/// one transaction, and a session that ends revokes its key in the transaction that ends it.
pub trait HarnessSessionRepo: Send + Sync {
    /// Writes the `active` session key and the `ready` session row together.
    fn create(
        &self,
        w: &crate::keys::KeyWrite,
        session_audit: &AuditEntry,
        key: &crate::keys::NewKey,
        secret: &crate::keys::IssuedSecret,
        session: &NewHarnessSession,
    ) -> impl Future<Output = Result<StoredHarnessSession, HarnessRepoError>> + Send;

    fn get(
        &self,
        id: litellm_domain::ids::HarnessSessionId,
    ) -> impl Future<Output = Result<Option<StoredHarnessSession>, HarnessRepoError>> + Send;

    /// The sessions of `team`, newest first.
    fn list_team(
        &self,
        team: TeamId,
    ) -> impl Future<Output = Result<Vec<StoredHarnessSession>, HarnessRepoError>> + Send;

    /// Moves the session by `event` under its row lock. An event that ends the session revokes its
    /// key in the same transaction. A session already past `event` is `InvalidTransition`, so two
    /// writers never both settle one session.
    fn apply(
        &self,
        w: &crate::keys::KeyWrite,
        session_audit: &AuditEntry,
        id: litellm_domain::ids::HarnessSessionId,
        event: litellm_domain::sandbox::session::SessionEvent,
    ) -> impl Future<Output = Result<StoredHarnessSession, HarnessRepoError>> + Send;

    fn heartbeat(
        &self,
        id: litellm_domain::ids::HarnessSessionId,
        at: jiff::Timestamp,
    ) -> impl Future<Output = Result<(), HarnessRepoError>> + Send;

    /// The live sessions that run under `parent`.
    fn live_of_parent(
        &self,
        parent: litellm_domain::ids::ApiKeyId,
    ) -> impl Future<Output = Result<Vec<litellm_domain::ids::HarnessSessionId>, HarnessRepoError>> + Send;

    /// Live sessions whose last heartbeat is before `heartbeat_before` (`Lost`) or whose deadline
    /// is at or before `now` (`Expired`), at most `limit`.
    fn due(
        &self,
        now: jiff::Timestamp,
        heartbeat_before: jiff::Timestamp,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<DueSession>, HarnessRepoError>> + Send;

    fn parent_grants(
        &self,
        parent: litellm_domain::ids::ApiKeyId,
        team: TeamId,
    ) -> impl Future<Output = Result<ParentGrants, HarnessRepoError>> + Send;

    /// Moves the billing cursor of a live session from `from_turns` to `from_turns + 1`, adding
    /// `add_seconds` to the seconds already charged and holding `next` as the operation that
    /// reserves what is left. `false` when the session is no longer at `from_turns`, so two
    /// writers of one report advance it once.
    fn record_billing(
        &self,
        id: litellm_domain::ids::HarnessSessionId,
        from_turns: u32,
        add_seconds: u64,
        next: Option<SessionBillingState>,
    ) -> impl Future<Output = Result<bool, HarnessRepoError>> + Send;

    /// Lets go of the reservation of a session whose operation was settled.
    fn clear_billing(
        &self,
        id: litellm_domain::ids::HarnessSessionId,
    ) -> impl Future<Output = Result<(), HarnessRepoError>> + Send;

    /// Marks a failed settlement attempt, so the sessions that fail go to the back of
    /// [`billing_unsettled`](Self::billing_unsettled).
    fn note_settlement_attempt(
        &self,
        id: litellm_domain::ids::HarnessSessionId,
    ) -> impl Future<Output = Result<(), HarnessRepoError>> + Send;

    /// Ended sessions that still hold a reservation, never tried first, at most `limit`.
    fn billing_unsettled(
        &self,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<StoredHarnessSession>, HarnessRepoError>> + Send;

    /// The live sessions that hold a reservation, with its operation, at most `limit`.
    fn billing_live(
        &self,
        limit: u32,
    ) -> impl Future<
        Output = Result<
            Vec<(
                litellm_domain::ids::HarnessSessionId,
                litellm_domain::ids::OperationId,
            )>,
            HarnessRepoError,
        >,
    > + Send;
}

/// Why a trace read failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TraceReadError {
    /// No request log is configured behind the routes.
    #[error("traces are not configured")]
    NotConfigured,
    /// The statement ran past its timeout.
    #[error("the trace query timed out")]
    Timeout,
    #[error("database error: {0}")]
    Db(String),
}

/// Reads agent traces out of the request log (design §8.23.13, §8.26): a trace is the rows that
/// share a `trace_id`, a span one row. Every read applies `scope` in the query itself and returns
/// metadata only, never a body.
pub trait TraceReadRepo: Send + Sync {
    /// Traces that began inside `window`, newest first, after `after` when given.
    fn traces<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
        after: Option<&'a TraceCursor>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<TraceSummary>, TraceReadError>>;

    /// The spans of each agent inside `window`.
    fn agents<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
    ) -> BoxFuture<'a, Result<Vec<AgentTraceSummary>, TraceReadError>>;

    /// At most `limit` spans of one trace, oldest first.
    fn spans<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
        trace_id: &'a str,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<SpanSummary>, TraceReadError>>;

    /// One span of one trace.
    fn span<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
        trace_id: &'a str,
        span_id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SpanSummary>, TraceReadError>>;
}

/// Which organizations' rows an administrator's listing may include: every row (global ones too),
/// or only those of these organizations. It is the part of a `VisibleScope` the platform
/// resources can honour; the app layer refuses every other scope before it reaches a repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdminReach {
    All,
    Orgs(Vec<OrgId>),
}

/// How the administrator's listing of memories narrows. `key_prefix` is a literal prefix.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MemoryAdminFilter {
    pub org: Option<OrgId>,
    pub user: Option<UserId>,
    pub team: Option<TeamId>,
    pub key_prefix: Option<String>,
}

/// The administrator's view of memories (design §8.23.5, the `memories` resource of §8.23.26).
pub trait MemoryAdminRepo: Send + Sync {
    /// The rows `reach` covers that match `filter`, ordered by id, those after `after`, at most
    /// `limit`.
    fn list_in(
        &self,
        reach: &AdminReach,
        filter: &MemoryAdminFilter,
        after: Option<MemoryId>,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<StoredMemory>, MemoryRepoError>> + Send;

    fn get_by_id(
        &self,
        id: MemoryId,
    ) -> impl Future<Output = Result<Option<StoredMemory>, MemoryRepoError>> + Send;

    /// Applies `change` only while the row is at `expected`; `None` when the row is gone or has
    /// changed since.
    fn update_at_version(
        &self,
        audit: &AuditEntry,
        id: MemoryId,
        expected: u64,
        change: &MemoryChange<'_>,
    ) -> impl Future<Output = Result<Option<StoredMemory>, MemoryRepoError>> + Send;

    fn delete_row(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        id: MemoryId,
    ) -> impl Future<Output = Result<(), MemoryRepoError>> + Send;
}

/// The administrator's listing of skills.
pub trait SkillAdminRepo: Send + Sync {
    /// The live skills `reach` covers, ordered by id.
    fn list_in(
        &self,
        reach: &AdminReach,
    ) -> impl Future<Output = Result<Vec<Skill>, SkillRepoError>> + Send;
}

/// A Claude Code plugin of the marketplace (§8.23.16): metadata and a source reference only.
#[derive(Debug, Clone, PartialEq)]
pub struct ClaudeCodePlugin {
    pub id: litellm_domain::ids::ClaudeCodePluginId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub plugin_version: Option<String>,
    pub description: Option<String>,
    pub manifest: serde_json::Value,
    pub enabled: bool,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
}

/// What a plugin is made of; the owner and the name are fixed at creation.
#[derive(Debug, Clone, PartialEq)]
pub struct ClaudeCodePluginSpec {
    pub plugin_version: Option<String>,
    pub description: Option<String>,
    pub manifest: serde_json::Value,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ClaudeCodePluginRepoError {
    #[error("not found")]
    NotFound,
    #[error("a plugin of this owner already uses the name")]
    DuplicateName,
    #[error("the plugin changed since it was read")]
    VersionConflict,
    #[error("database error: {0}")]
    Db(String),
}

/// One guardrail run of a request as the gateway's log stores it: the mode it ran in and the
/// status word of `guardrail_results`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredGuardrailRun {
    pub mode: String,
    pub status: String,
}

/// What the stored records of one request add to its spend events for a compliance check
/// (design §8.23.22): the model group the caller asked for and every guardrail run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestEvidence {
    pub model: Option<String>,
    pub guardrails: Vec<StoredGuardrailRun>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ComplianceRepoError {
    #[error("database error: {0}")]
    Db(String),
}

pub trait ClaudeCodePluginRepo: Send + Sync {
    fn create(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::ClaudeCodePluginId,
        owner_org: Option<OrgId>,
        name: &str,
        spec: &ClaudeCodePluginSpec,
    ) -> impl Future<Output = Result<ClaudeCodePlugin, ClaudeCodePluginRepoError>> + Send;

    fn get(
        &self,
        id: litellm_domain::ids::ClaudeCodePluginId,
    ) -> impl Future<Output = Result<Option<ClaudeCodePlugin>, ClaudeCodePluginRepoError>> + Send;

    /// The live plugins `reach` covers, ordered by id.
    fn list_in(
        &self,
        reach: &AdminReach,
    ) -> impl Future<Output = Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError>> + Send;

    /// Replaces the mutable fields while the row is at `expected`.
    fn replace(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::ClaudeCodePluginId,
        expected: u64,
        spec: &ClaudeCodePluginSpec,
    ) -> impl Future<Output = Result<ClaudeCodePlugin, ClaudeCodePluginRepoError>> + Send;

    fn set_enabled(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::ClaudeCodePluginId,
        expected: u64,
        enabled: bool,
    ) -> impl Future<Output = Result<ClaudeCodePlugin, ClaudeCodePluginRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::ClaudeCodePluginId,
    ) -> impl Future<Output = Result<(), ClaudeCodePluginRepoError>> + Send;

    /// The enabled plugins that belong to no organization: what an unauthenticated reader may see.
    fn enabled_global(
        &self,
    ) -> impl Future<Output = Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError>> + Send;
}

/// Who reads the marketplace with a key: the organization, team and project of the key and the
/// key itself, which together decide the plugins it may see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarketplaceReader {
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub key: Option<litellm_domain::ids::ApiKeyId>,
}

/// The `allowed_plugins` lists of a reader's layers; an empty list does not restrict.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AllowedPluginLists {
    pub key: Vec<String>,
    pub project: Vec<String>,
    pub team: Vec<String>,
}

/// What a keyed marketplace read loads (design §8.23.16).
pub trait MarketplaceRepo: Send + Sync {
    /// The live plugins the reader's organization may see: enabled global ones, its own enabled
    /// private ones, and a disabled one of those two owners that a grant names for the reader's
    /// organization, team or project. Another organization's plugin is never in it.
    fn candidates(
        &self,
        reader: &MarketplaceReader,
    ) -> impl Future<Output = Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError>> + Send;

    /// The lists of the reader's layers; `None` when a layer the reader names cannot be found,
    /// which the caller treats as no plugins at all.
    fn allowed_lists(
        &self,
        reader: &MarketplaceReader,
    ) -> impl Future<Output = Result<Option<AllowedPluginLists>, ClaudeCodePluginRepoError>> + Send;
}

/// Reads the evidence of a request of `org`. The caller has already decided that the request is
/// visible to it; the organization only keeps one request's records from another's.
pub trait ComplianceRepo: Send + Sync {
    fn evidence(
        &self,
        org: OrgId,
        request: RequestId,
    ) -> impl Future<Output = Result<RequestEvidence, ComplianceRepoError>> + Send;
}
