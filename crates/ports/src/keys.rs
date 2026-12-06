//! Key issuance, rotation, claim and state writes (design §6.1, §8.11.3; plan Task 16, D18, D27,
//! D28).
//!
//! Each write method is one transaction. Issuing methods (`create`, `rotate`, `claim`) first take
//! the caller's idempotency slot (`idempotency_keys`, `completed = true`, the key id as
//! `resource_id`; a live record of the same key answers `SecretAlreadyIssued` or
//! `IdempotencyMismatch` and the transaction writes nothing), so a rolled-back issue leaves no
//! record. Only the key's sha256 hash and prefix are persisted. Every state change writes a
//! `key_lifecycle` outbox event (ids and time only); management writes also record an
//! `audit_log` row with its `admin_audit` event and bump the key's organization revision (D17).
//!
//! Lock order (ruling C2): organization → team → project → owner user → its covering membership
//! or the owning ServiceAccount (all `FOR KEY SHARE`, each re-checked live, the owner `active`)
//! → keys `FOR UPDATE` in id order. Lifecycle cascades lock parents `FOR UPDATE` in the same
//! order, so an issue either commits before a cascade scans the keys or sees the parent gone.
//! A successor (rotation or pending claim) copies its predecessor's owner and bound role: the
//! successor row is built from the predecessor row, never from caller input.

use std::collections::BTreeSet;
use std::future::Future;
use std::time::Duration;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::authz::{KeyScope, Role, Target};
use litellm_domain::ids::{
    AgentId, ApiKeyId, EventId, OrgId, ProjectId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::keys::{KeyHash, KeyPrefix, KeyTimes};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::limits::LimitPolicy;
use litellm_domain::state::InvalidTransition;
use litellm_domain::state::api_key::{ApiKeyEvent, ApiKeyState, BlockReason};
use litellm_util::secret::SecretValue;

use crate::idempotency::IdempotencyKey;
use crate::jobs::{JobError, LeaderLease};
use crate::tenancy::{AuditEntry, TenancyError};

/// Who a key belongs to. A ServiceAccount's key carries the role bound to it at creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyOwner {
    User(UserId),
    ServiceAccount(ServiceAccountId, Role),
}

/// A key to issue; the owner's role comes from the database, not from the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct NewKey {
    pub id: ApiKeyId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub owner: KeyOwner,
    pub name: String,
    pub scopes: BTreeSet<KeyScope>,
    pub allowed_models: Vec<String>,
    /// Prompt names the key may reference; empty = none (fail closed).
    pub allowed_prompts: Vec<String>,
    /// Search tool names the key may use (§8.23.9).
    pub allowed_search_tools: Vec<String>,
    /// Policy names attached directly to the key (§8.23.2).
    pub policies: Vec<String>,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    pub limit_policy: Option<LimitPolicy>,
    pub expires_at: Option<Timestamp>,
    /// Periodic rotation (D27): the first `next_rotation_at` is issue time plus this.
    pub rotation_interval: Option<Duration>,
    /// The key's client allowlist (`scoped_ip_allowlist`); `None` is unconfigured.
    pub allowed_cidrs: Option<Vec<IpNet>>,
    /// The routes the key may call (`key_route_acl`); `None` allows every route.
    pub allowed_routes: Option<Vec<String>>,
    /// The agent the key acts as (§8.23.7); `None` for every other key. A rotation keeps it.
    pub agent: Option<AgentId>,
    /// The cache controls the key may set on a request (`cache_control_check`); `None` allows
    /// every cache control, an empty list none.
    pub allowed_cache_controls: Option<Vec<String>>,
    pub kind: KeyKind,
    pub origin: KeyOrigin,
}

/// How a key came to exist: through the management API (`Manual`), minted for the console's
/// playground and assistant (`Playground`: short-lived, one live key per user and team) or issued
/// to a user by the CLI login flow (`CliLogin`: one live key per user and integration name).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyOrigin {
    Manual,
    Playground,
    CliLogin,
}

impl KeyOrigin {
    pub fn name(self) -> &'static str {
        match self {
            KeyOrigin::Manual => "manual",
            KeyOrigin::Playground => "playground",
            KeyOrigin::CliLogin => "cli_login",
        }
    }
}

/// Which keys of the same owner, origin and name a new session-issued key replaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplaceScope {
    /// Only those of the same team (the playground: one key per user and team).
    SameTeam,
    /// Those of every team (the CLI login: one key per user and integration name).
    AnyTeam,
}

/// What a key is for: `SandboxSession` keys are issued with a harness session and are never
/// managed by hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyKind {
    Standard,
    SandboxSession,
}

impl KeyKind {
    pub fn name(self) -> &'static str {
        match self {
            KeyKind::Standard => "standard",
            KeyKind::SandboxSession => "sandbox_session",
        }
    }
}

/// The persisted form of a freshly rendered key.
#[derive(Debug, Clone, Copy)]
pub struct IssuedSecret {
    pub hash: KeyHash,
    pub prefix: KeyPrefix,
}

/// The one response that carries a key's plaintext (`SecretValue`: redacted in `Debug`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issued {
    pub key: ApiKeyId,
    pub secret: SecretValue,
}

/// The audit record, `key_lifecycle` event id and business time of one management write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyWrite {
    pub audit: AuditEntry,
    pub event: EventId,
    pub now: Timestamp,
}

/// A live key as its rows say: its authorization target (`key` is its own id), owner,
/// predecessor, state and tags (a successor copies them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredKey {
    pub target: Target,
    pub owner: KeyOwner,
    pub predecessor: Option<ApiKeyId>,
    pub state: ApiKeyState,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    pub allowed_cidrs: Option<Vec<IpNet>>,
    pub allowed_routes: Option<Vec<String>>,
}

/// The tags a key of a team may carry (§6.1 tag trust, E-FR-1 ③): the team's `allowed_tags` and
/// the live tags registered in its organization.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TeamTags {
    pub allowed: BTreeSet<String>,
    pub registered: BTreeSet<String>,
}

/// The team and bound role of a live ServiceAccount.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServiceAccountInfo {
    pub team: TeamId,
    pub role: Role,
}

/// A live key that carries an allowlist or route ACL, for the license's `gated-configs` listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyNetworkUse {
    pub key: ApiKeyId,
    pub org: OrgId,
    pub cidrs: bool,
    pub routes: bool,
}

/// A live key with a deadline at or before the scan time: its earliest such deadline, its state,
/// the instants that drive its time-based transitions and whether it already has a pending claim
/// (D27).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DueKey {
    pub id: ApiKeyId,
    pub due_at: Timestamp,
    pub state: ApiKeyState,
    pub times: KeyTimes,
    pub has_pending: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeyError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error(transparent)]
    InvalidTransition(InvalidTransition),
    /// A retry of a committed issue (409 `secret_already_issued`); the secret is not shown again.
    #[error("secret already issued for key {key}")]
    SecretAlreadyIssued { key: ApiKeyId },
    /// The idempotency key was used with a different request (422).
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    /// An edit at a version the key has moved past (409 `version_conflict`).
    #[error("the key changed since it was read")]
    VersionConflict,
    #[error("claim window has passed")]
    ClaimExpired,
    /// The owner user is not active or no longer a member covering the key's team, or the
    /// owning ServiceAccount is disabled.
    #[error("key owner is unavailable")]
    OwnerUnavailable,
    #[error("invalid input: {0}")]
    Validation(String),
    /// The configuration needs a feature the license does not grant (403 `license_required`).
    /// A restricted key may only issue keys whose allowlist and route ACL lie inside its own.
    #[error("the key's network controls exceed those of the issuing key")]
    NetworkExceedsCaller,
    #[error("feature `{}` requires a license", feature.id())]
    LicenseRequired { feature: FeatureId },
    /// A job write whose lease is no longer current; the run must stop.
    #[error(transparent)]
    Fenced(JobError),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

impl From<TenancyError> for KeyError {
    fn from(e: TenancyError) -> KeyError {
        match e {
            TenancyError::Forbidden | TenancyError::RoleAboveActor => KeyError::Forbidden,
            TenancyError::NotFound => KeyError::NotFound,
            TenancyError::Validation(why) => KeyError::Validation(why),
            TenancyError::Persistence(why) => KeyError::Persistence(why),
            TenancyError::LicenseRequired { feature } => KeyError::LicenseRequired { feature },
            other @ (TenancyError::Conflict(_)
            | TenancyError::CascadeConflict { .. }
            | TenancyError::ResourceBindings { .. }
            | TenancyError::LicenseLimit(_)) => KeyError::Persistence(other.to_string()),
        }
    }
}

/// Key persistence. Ids come from the caller; each write method is one transaction.
pub trait KeyRepo: Send + Sync {
    /// Usable keys (not revoked or expired) of `org`, or of every organization for `None`, that
    /// carry a non-empty allowlist or route ACL.
    fn gated_networks(
        &self,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<KeyNetworkUse>, KeyError>> + Send;

    /// A live key (`NotFound` if missing or deleted).
    fn load(&self, id: ApiKeyId) -> impl Future<Output = Result<StoredKey, KeyError>> + Send;

    /// The tags a key of the live `team` may carry (`NotFound` if missing or deleted).
    fn team_tags(&self, team: TeamId) -> impl Future<Output = Result<TeamTags, KeyError>> + Send;

    /// The owner of a live agent: `None` for a gateway-wide one; `NotFound` if the agent is
    /// missing or deleted.
    fn agent_owner(
        &self,
        agent: AgentId,
    ) -> impl Future<Output = Result<Option<OrgId>, KeyError>> + Send;

    /// A live ServiceAccount (`NotFound` if missing or deleted).
    fn service_account(
        &self,
        id: ServiceAccountId,
    ) -> impl Future<Output = Result<ServiceAccountInfo, KeyError>> + Send;

    /// Issues an `active` key.
    fn create(
        &self,
        w: &KeyWrite,
        k: &NewKey,
        s: &IssuedSecret,
        idem: &IdempotencyKey,
    ) -> impl Future<Output = Result<(), KeyError>> + Send;

    /// Issues the user-owned key `k` (origin `Playground` or `CliLogin`) after revoking every
    /// other live key of the same owner, origin and name (`scope` says whether the team must match
    /// too), in one transaction serialized per owner and name. `next_write` supplies the audit and
    /// event ids of each revocation. Returns the keys it revoked.
    fn replace_session_key(
        &self,
        w: &KeyWrite,
        k: &NewKey,
        s: &IssuedSecret,
        scope: ReplaceScope,
        next_write: &(dyn Fn() -> KeyWrite + Send + Sync),
    ) -> impl Future<Output = Result<Vec<ApiKeyId>, KeyError>> + Send;

    /// Issues `new_id` as the successor of the `active` predecessor, which becomes `rotating`
    /// until `grace_until`; the predecessor's pending claim, if any, is revoked.
    fn rotate(
        &self,
        w: &KeyWrite,
        predecessor: ApiKeyId,
        new_id: ApiKeyId,
        s: &IssuedSecret,
        grace_until: Timestamp,
        idem: &IdempotencyKey,
    ) -> impl Future<Output = Result<(), KeyError>> + Send;

    /// Live keys due at `now` (`now` is the business clock, D36), at most `limit`, ordered by
    /// `(due_at, id)` and strictly after `after` (a keyset cursor, so a caller pages through every
    /// due key even when some are skipped): `active`/`blocked` past `expires_at`, `rotating` past
    /// `grace_until`, `pending_claim` past `claim_expires_at`, and `active` past
    /// `next_rotation_at` without a pending claim already (one index range scan each).
    fn due_keys(
        &self,
        now: Timestamp,
        after: Option<(Timestamp, ApiKeyId)>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<DueKey>, KeyError>> + Send;

    /// Periodic rotation (D27): a `pending_claim` successor without secret, and the
    /// predecessor's `next_rotation_at` advanced by one rotation interval. A predecessor with a
    /// pending claim already keeps it (`false`, nothing written).
    fn create_pending(
        &self,
        event: EventId,
        predecessor: ApiKeyId,
        new_id: ApiKeyId,
        claim_expires_at: Timestamp,
        lease: &LeaderLease,
        now: Timestamp,
    ) -> impl Future<Output = Result<bool, KeyError>> + Send;

    /// Issues the secret of a pending claim: the owner must still be available, the record
    /// unexpired (`ClaimExpired`, nothing written) and the predecessor `active`; the
    /// predecessor becomes `rotating` until `grace_until`.
    fn claim(
        &self,
        w: &KeyWrite,
        pending: ApiKeyId,
        s: &IssuedSecret,
        grace_until: Timestamp,
        idem: &IdempotencyKey,
    ) -> impl Future<Output = Result<(), KeyError>> + Send;

    /// Revokes a key (a pending claim is cancelled).
    fn revoke(
        &self,
        w: &KeyWrite,
        key: ApiKeyId,
    ) -> impl Future<Output = Result<(), KeyError>> + Send;

    fn block(
        &self,
        w: &KeyWrite,
        key: ApiKeyId,
        reason: BlockReason,
    ) -> impl Future<Output = Result<(), KeyError>> + Send;

    fn unblock(
        &self,
        w: &KeyWrite,
        key: ApiKeyId,
        reason: BlockReason,
    ) -> impl Future<Output = Result<(), KeyError>> + Send;

    /// A time-based transition (`GraceElapsed`, `ClaimExpired`, `Expire`) of the key-lifecycle
    /// job, applied only if it is still due at `now` under the key's row lock (`false`
    /// otherwise, nothing written).
    fn apply_lifecycle(
        &self,
        event_id: EventId,
        key: ApiKeyId,
        event: ApiKeyEvent,
        lease: &LeaderLease,
        now: Timestamp,
    ) -> impl Future<Output = Result<bool, KeyError>> + Send;
}

/// A key whose plaintext was just handed to its caller, after the issuing transaction committed.
pub struct KeyIssue<'a> {
    pub org: OrgId,
    pub team: TeamId,
    pub key: ApiKeyId,
    pub secret: &'a SecretValue,
}

/// Runs after a key is issued, rotated or claimed. It cannot fail the issue: whatever goes wrong
/// is the hook's to record.
pub trait KeyIssuedHook: Send + Sync {
    fn issued<'a>(&'a self, issue: &'a KeyIssue<'a>) -> futures_util::future::BoxFuture<'a, ()>;
}

/// A key as the management API lists and shows it: never its hash or secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyRow {
    pub id: ApiKeyId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub owner: Option<UserId>,
    pub owner_service_account: Option<ServiceAccountId>,
    pub name: Option<String>,
    pub state: String,
    pub prefix: Option<String>,
    pub scopes: Vec<String>,
    pub allowed_models: Vec<String>,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    /// The agents the key may reach; `None` is unrestricted.
    pub allowed_agents: Option<Vec<AgentId>>,
    pub expires_at: Option<Timestamp>,
    pub origin: String,
    /// The key opts out of every `default_on` global guardrail (license `guardrail_opt_out`).
    pub disable_global_guardrails: bool,

    /// The agent the key acts as; `None` for every other key.
    pub agent: Option<AgentId>,
    pub version: u64,
    pub deleted: bool,
}

/// What a key list is narrowed to, beside the caller's visible scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyListFilter {
    /// Matches the start of the key's name or its prefix.
    pub q: Option<String>,
    /// Shows the deleted keys only.
    pub deleted: bool,
    pub project: Option<ProjectId>,
    pub team: Option<TeamId>,
    pub owner: Option<UserId>,
    /// Only the keys of this agent.
    pub agent: Option<AgentId>,
}

/// The fields of a key an administrator may change in place; `None` leaves a field alone. Wider
/// access (more scopes, a later expiry, other network controls) is a new key by rotation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyPatch {
    pub name: Option<String>,
    pub allowed_models: Option<Vec<String>>,
    pub allowed_tags: Option<Vec<String>>,
    pub default_tags: Option<Vec<String>>,
    pub policies: Option<Vec<String>>,
    pub allowed_prompts: Option<Vec<String>>,
    pub allowed_search_tools: Option<Vec<String>>,
    /// The passthrough route ACL: the outer `Option` says whether to change the list, the inner
    /// `None` clears it back to the default (no ACL). A licensed feature to set or widen.
    pub allowed_passthrough_routes: Option<Option<Vec<String>>>,
    pub denied_passthrough_routes: Option<Option<Vec<String>>>,
    /// Opts the key out of the `default_on` global guardrails. Guardrail governance: only an actor
    /// who may write teams of the key's organization may change it.
    pub disable_global_guardrails: Option<bool>,
    /// The agents the key may reach: the outer `Option` says whether to change the list, the inner
    /// `None` lifts the restriction (every agent the team allows). An empty list reaches none.
    pub allowed_agents: Option<Option<Vec<AgentId>>>,
}

/// Listing, reading and editing keys for the management API (design §8.11.3).
/// A key's passthrough route ACL as stored: `(allowed, denied)`, `None` for no list.
pub type PassthroughAcl = (Option<Vec<String>>, Option<Vec<String>>);

pub trait KeyAdminRepo: Send + Sync {
    /// The keys `scope` can see, narrowed by `filter`, ordered by id after `after`; the
    /// visibility predicate is part of the query.
    fn list_keys(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        filter: &KeyListFilter,
        after: Option<ApiKeyId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<KeyRow>, KeyError>> + Send;

    fn get_key(&self, id: ApiKeyId) -> impl Future<Output = Result<KeyRow, KeyError>> + Send;

    /// The key's passthrough route ACL as stored: `(allowed, denied)`, `None` for no list.
    fn passthrough_acl(
        &self,
        id: ApiKeyId,
    ) -> impl Future<Output = Result<PassthroughAcl, KeyError>> + Send;

    /// Updates the key at `expected_version` (`Validation` naming the version when it moved),
    /// audits the write and bumps its organization's revision; returns the new version.
    fn update_key(
        &self,
        w: &KeyWrite,
        id: ApiKeyId,
        expected_version: u64,
        patch: &KeyPatch,
    ) -> impl Future<Output = Result<u64, KeyError>> + Send;
}
