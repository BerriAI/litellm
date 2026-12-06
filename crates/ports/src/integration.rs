//! Integration driver and storage ports (§8.19.3, §8.19.6): what a destination implements and
//! what the sequencer, delivery workers and the admin API read and write.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, EventId, InstanceId, IntegrationId, OrgId, TeamId,
};
use litellm_domain::integrations::consent::{ConsentTarget, DataCategory};
use litellm_domain::integrations::export::{DayWindow, LastDone};
use litellm_domain::integrations::policy::{ContentMode, LoggingPolicy};
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::resilience::BreakerSnapshot;
use litellm_util::secret::SecretValue;

use crate::egress::Egress;
use crate::idempotency::IdempotencyKey;
use crate::jobs::{JobError, LeaderLease};
use crate::tenancy::AuditEntry;

/// A destination's configuration with its secrets already opened. `Debug` prints secret names
/// only.
#[derive(Clone)]
pub struct ResolvedConfig {
    pub id: IntegrationId,
    pub kind: IntegrationKind,
    pub scope: IntegrationScope,
    pub config: serde_json::Value,
    pub secrets: BTreeMap<String, SecretValue>,
}

impl fmt::Debug for ResolvedConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedConfig")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("scope", &self.scope)
            .field("config", &self.config)
            .field("secrets", &self.secrets.keys().collect::<Vec<_>>())
            .finish()
    }
}

pub struct DeliveryCx<'a> {
    pub cfg: &'a ResolvedConfig,
    pub egress: &'a dyn Egress,
    pub now: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("invalid field {path}")]
    InvalidField { path: String },
    #[error("unsupported transport")]
    UnsupportedTransport,
    #[error("destination url refused")]
    UrlRefused,
    #[error("missing secret {name}")]
    MissingSecret { name: String },
    #[error("field {path} rejected: {reason}")]
    Rejected { path: String, reason: String },
}

/// The fields a kind's configuration may carry, generated from the manifest (§8.19.6).
pub trait ConfigSchemas: Send + Sync {
    /// The path of the first field the kind's schema refuses.
    fn check(&self, kind: IntegrationKind, config: &serde_json::Value) -> Result<(), String>;

    /// The JSON Schema the manifest generated for the kind.
    fn schema(&self, kind: IntegrationKind) -> Option<serde_json::Value>;
}

pub trait IntegrationDriver: Send + Sync {
    fn kind(&self) -> IntegrationKind;

    fn batch_policy(&self) -> BatchPolicy;

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>>;

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>>;
}

/// The half-open interval of a scheduled export, `[from, to)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportWindow {
    pub from: Timestamp,
    pub to: Timestamp,
}

/// One aggregated or raw usage row handed to a scheduled exporter.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportRow {
    pub event_id: EventId,
    pub at: Timestamp,
    pub values: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportReceipt {
    pub rows: u64,
    pub remote_ref: Option<String>,
}

pub trait ExportDriver: Send + Sync {
    fn kind(&self) -> IntegrationKind;

    fn export<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        window: ExportWindow,
        rows: &'a [ExportRow],
    ) -> BoxFuture<'a, Result<ExportReceipt, DeliveryError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceOutcome {
    pub moved: u32,
    pub deduplicated: u32,
    pub high: u64,
}

/// Events with `after_seq < seq <= up_to_seq` visible to `scope`, restricted to `kinds`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeQuery {
    pub scope: IntegrationScope,
    pub kinds: Vec<EventKind>,
    pub after_seq: u64,
    pub up_to_seq: u64,
    pub limit: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EventLogError {
    #[error(transparent)]
    Job(#[from] JobError),
    #[error("event decoding failed: {0}")]
    Decode(String),
    #[error("database error: {0}")]
    Db(String),
}

/// The channel the sequencer notifies after every committed batch; the payload is the new high
/// watermark.
pub const EVENT_NOTIFY_CHANNEL: &str = "litellm_events";

pub trait EventLogRepo: Send + Sync {
    fn sequence_batch<'a>(
        &'a self,
        lease: &'a LeaderLease,
        limit: u32,
    ) -> BoxFuture<'a, Result<SequenceOutcome, EventLogError>>;

    fn read_range<'a>(
        &'a self,
        q: &'a RangeQuery,
    ) -> BoxFuture<'a, Result<Vec<IntegrationEvent>, EventLogError>>;

    fn watermark(&self) -> BoxFuture<'_, Result<u64, EventLogError>>;

    /// Rows still waiting in `event_outbox`.
    fn outbox_depth(&self) -> BoxFuture<'_, Result<u64, EventLogError>>;
}

/// What one retention pass did to the event log and to the destinations behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RetentionOutcome {
    pub dropped_partitions: i32,
    /// Destinations whose cursor was `active` and fell behind the dropped range.
    pub stalled: u32,
    /// Destinations that received a skipped-range record, whatever their state.
    pub gaps: u32,
}

/// A destination whose cursor is `stalled`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StalledDestination {
    pub integration_id: IntegrationId,
    pub org: Option<OrgId>,
    pub kind: String,
}

/// The cleanup the daily `EventLogRetention` job performs (§8.19.3, §8.19.8).
pub trait EventLogRetentionRepo: Send + Sync {
    /// In one transaction under the job's fence: drops the `event_log` partitions that end at or
    /// before `cutoff` and, for every destination whose cursor sits before the dropped range,
    /// records the skipped seq range in `integration_gaps` and moves the cursor to the end of
    /// it. An `active` cursor becomes `stalled`, a `deferred_unlicensed` one keeps its state
    /// and records `deferred_evicted`. A leased holder is fenced out. Nothing is dropped when
    /// any partition name is outside the naming rule.
    fn enforce<'a>(
        &'a self,
        lease: &'a LeaderLease,
        cutoff: Timestamp,
    ) -> BoxFuture<'a, Result<RetentionOutcome, JobError>>;

    fn stalled(&self) -> BoxFuture<'_, Result<Vec<StalledDestination>, JobError>>;

    /// Deletes up to `limit` dedup entries that expired before `now`; returns how many went.
    fn purge_dedup<'a>(
        &'a self,
        lease: &'a LeaderLease,
        now: Timestamp,
        limit: u32,
    ) -> BoxFuture<'a, Result<u64, JobError>>;

    /// Deletes up to `limit` sealed payloads whose own `expires_at` is before `now`, whatever
    /// their team or day; returns how many went.
    fn purge_payloads<'a>(
        &'a self,
        lease: &'a LeaderLease,
        now: Timestamp,
        limit: u32,
    ) -> BoxFuture<'a, Result<u64, JobError>>;
}

/// How long `event_log` rows are kept when the configuration does not say (§8.19.3, seven days).
pub const DEFAULT_EVENT_LOG_RETENTION: Duration = Duration::from_secs(7 * 86_400);

/// How long a cursor lease lasts without renewal.
pub const LEASE_TTL: Duration = Duration::from_secs(60);

/// Proof of a cursor lease. `advance`, `fail`, `renew` and `release` check `lease_epoch`
/// against the stored one. `claimed_at` is the `now` of the claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClaimedCursor {
    pub integration_id: IntegrationId,
    pub cursor_seq: u64,
    pub lease_epoch: u64,
    pub claimed_at: Timestamp,
    pub breaker: BreakerSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailureRecord {
    pub next_attempt_at: Timestamp,
    pub breaker: BreakerSnapshot,
    pub error: String,
    /// A permanent batch failure pauses the destination instead of retrying it.
    pub pause: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CursorError {
    #[error("cursor lease lost")]
    LeaseLost,
    #[error("cursor not found")]
    NotFound,
    #[error("rewind target is older than the retained log, which starts after seq {floor}")]
    BeforeRetention { floor: u64 },
    #[error("rewind target is ahead of the cursor")]
    AheadOfCursor,
    #[error("database error: {0}")]
    Db(String),
}

pub trait CursorRepo: Send + Sync {
    /// Leases up to `slots` destinations that are active, not paused, unleased (or whose lease
    /// expired) and due at `now`, oldest `next_attempt_at` first. Every claim bumps the
    /// destination's `lease_epoch`.
    fn claim(
        &self,
        instance: InstanceId,
        slots: u32,
        now: Timestamp,
    ) -> BoxFuture<'_, Result<Vec<ClaimedCursor>, CursorError>>;

    /// Moves the cursor to `to_seq`, stores the breaker snapshot and clears the last error. The
    /// destination goes behind older ones in the claim order.
    fn advance<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        to_seq: u64,
        breaker: BreakerSnapshot,
    ) -> BoxFuture<'a, Result<(), CursorError>>;

    fn fail<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        outcome: FailureRecord,
    ) -> BoxFuture<'a, Result<(), CursorError>>;

    /// Extends the lease to `now + LEASE_TTL`.
    fn renew<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<(), CursorError>>;

    fn release<'a>(&'a self, c: &'a ClaimedCursor) -> BoxFuture<'a, Result<(), CursorError>>;

    /// Moves the cursor back to `to_seq` and voids any lease on it. Refused when events after
    /// `to_seq` are no longer in the log.
    fn rewind(
        &self,
        integration: IntegrationId,
        to_seq: u64,
    ) -> BoxFuture<'_, Result<(), CursorError>>;

    /// Returns a `stalled` or `misconfigured` cursor to `active`, due at `now`, with the
    /// failure counters and breaker reset. A cursor in any other state is left as is.
    fn resume(
        &self,
        integration: IntegrationId,
        now: Timestamp,
    ) -> BoxFuture<'_, Result<(), CursorError>>;

    /// Parks an unlicensed destination (§8.17.13): the cursor stays where it is, no failure is
    /// counted, the state becomes `deferred_unlicensed` and the destination is due again at
    /// `retry_at`.
    fn defer_unlicensed<'a>(
        &'a self,
        c: &'a ClaimedCursor,
        retry_at: Timestamp,
    ) -> BoxFuture<'a, Result<(), CursorError>>;

    /// Returns every `deferred_unlicensed` cursor of a destination of one of `kinds` to
    /// `active`, due at `now`, and reports how many moved. Cursors of other kinds stay parked.
    fn resume_deferred<'a>(
        &'a self,
        kinds: &'a [IntegrationKind],
        now: Timestamp,
    ) -> BoxFuture<'a, Result<u64, CursorError>>;
}

/// Whether the license lets a destination use `feature` right now. The adapter over the license
/// gate lives with the license code; `scope_key` names the owner of the destination for the
/// gate's once-per-hour alert.
pub trait DeliveryEntitlement: Send + Sync {
    fn entitled(&self, feature: FeatureId, scope_key: &str) -> bool;
}

/// The bounds `[integrations] deferred_retention` and `deferred_capacity` put on the events an
/// unlicensed destination holds back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeferredLimits {
    pub retention: Duration,
    pub capacity_bytes: u64,
}

/// A range of events an unlicensed destination gave up on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeferredEviction {
    pub integration_id: IntegrationId,
    pub org: Option<OrgId>,
    pub kind: IntegrationKind,
    pub from_seq: u64,
    pub to_seq: u64,
    /// Events of the range the destination would have received.
    pub events: u64,
}

pub trait DeferredBacklogRepo: Send + Sync {
    /// In one transaction under the job's fence: for every `deferred_unlicensed` cursor, takes
    /// the oldest events beyond `limits` out of its range, records them in `integration_gaps`
    /// (reason `deferred_evicted`) and moves the cursor past them. A leased holder is fenced
    /// out. Only events the destination would receive count towards the capacity.
    fn evict<'a>(
        &'a self,
        lease: &'a LeaderLease,
        now: Timestamp,
        limits: DeferredLimits,
    ) -> BoxFuture<'a, Result<Vec<DeferredEviction>, JobError>>;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RepoError {
    #[error("not found")]
    NotFound,
    #[error("conflict")]
    Conflict,
    #[error("config field {path} holds a secret value, store it as a credential")]
    SecretInConfig { path: String },
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    #[error("database error: {0}")]
    Db(String),
}

/// A parked event: the metadata copy `integration_dlq.event` keeps (never the content), so a
/// replay works after the event log dropped the row.
#[derive(Debug, Clone, PartialEq)]
pub struct DlqEntry {
    pub event: IntegrationEvent,
    pub reason: String,
    pub attempts: u32,
    pub parked_at: Timestamp,
    /// The event carried content when it was parked; the copy does not, so a replay can only
    /// report that the content is gone (§8.19.4).
    pub had_content: bool,
}

pub trait DlqRepo: Send + Sync {
    /// Parks `entry`; parking the same seq again replaces the earlier row.
    fn push<'a>(
        &'a self,
        integration: IntegrationId,
        entry: &'a DlqEntry,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// Entries in seq order.
    fn list(
        &self,
        integration: IntegrationId,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<DlqEntry>, RepoError>>;

    /// Resets the entry's attempt counter and returns it for redelivery.
    fn replay(
        &self,
        integration: IntegrationId,
        seq: u64,
    ) -> BoxFuture<'_, Result<DlqEntry, RepoError>>;

    fn discard(&self, integration: IntegrationId, seq: u64)
    -> BoxFuture<'_, Result<(), RepoError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapReason {
    Retention,
    DeferredEvicted,
}

/// The seq range `[from_seq, to_seq]` a destination never consumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gap {
    pub from_seq: u64,
    pub to_seq: u64,
    pub reason: GapReason,
    pub recorded_at: Timestamp,
}

pub trait GapRepo: Send + Sync {
    /// Records `gap`; a gap with the same `from_seq` keeps the larger `to_seq`.
    fn record(&self, integration: IntegrationId, gap: Gap) -> BoxFuture<'_, Result<(), RepoError>>;

    /// Gaps in `from_seq` order.
    fn list(&self, integration: IntegrationId) -> BoxFuture<'_, Result<Vec<Gap>, RepoError>>;
}

/// A stored destination. Secrets live in the credential `credential_id` points at, never in
/// `config`. `version` is assigned by the repository (1 on create, +1 on every update).
#[derive(Debug, Clone, PartialEq)]
pub struct IntegrationRecord {
    pub id: IntegrationId,
    pub kind: IntegrationKind,
    pub scope: IntegrationScope,
    pub name: String,
    pub enabled: bool,
    pub config: serde_json::Value,
    pub credential_id: Option<CredentialId>,
    pub event_kinds: Vec<EventKind>,
    pub suppress_inherited: bool,
    pub content: ContentMode,
    pub version: u64,
    pub created_by: String,
}

pub trait IntegrationRepo: Send + Sync {
    /// Stores the destination and starts its cursor at the current watermark in one
    /// transaction. Fails with `SecretInConfig` when `config` carries a secret value and with
    /// `Conflict` when the name is taken.
    fn create<'a>(&'a self, rec: &'a IntegrationRecord) -> BoxFuture<'a, Result<(), RepoError>>;

    fn by_id(
        &self,
        id: IntegrationId,
    ) -> BoxFuture<'_, Result<Option<IntegrationRecord>, RepoError>>;

    fn list(&self) -> BoxFuture<'_, Result<Vec<IntegrationRecord>, RepoError>>;

    /// Replaces everything but `id`, `kind`, `scope` and `created_by`, provided `rec.version`
    /// is still the stored one (`Conflict` otherwise).
    fn update<'a>(&'a self, rec: &'a IntegrationRecord) -> BoxFuture<'a, Result<(), RepoError>>;

    fn delete(&self, id: IntegrationId) -> BoxFuture<'_, Result<(), RepoError>>;

    /// The organizations that consented (`plugin_consents`) to the global destination `id`
    /// receiving their events.
    fn consenting_orgs(
        &self,
        id: IntegrationId,
    ) -> BoxFuture<'_, Result<BTreeSet<OrgId>, RepoError>>;
}

/// A scope as a writer names it, before the database says what the named row belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeRef {
    Global,
    Org(OrgId),
    Team(TeamId),
    Key(ApiKeyId),
}

/// Who owns the row a policy or consent is attached to, read from the database.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyOwner {
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub key: Option<ApiKeyId>,
}

/// Where a logging policy lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyRef {
    Org(OrgId),
    Team(TeamId),
    Key(ApiKeyId),
}

/// The rows a list may touch, taken from the caller's [`VisibleScope`] (the single visible-scope
/// rule, `litellm_domain::admin::visible_scope`) with [`Visibility::of`]. It narrows the query to
/// exactly the rows the caller may read; every returned row is still authorized one by one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Visibility {
    pub platform: bool,
    pub orgs: Vec<OrgId>,
    pub teams: Vec<TeamId>,
}

impl Visibility {
    /// The query narrowing of `scope`. Integration, export, consent and guardrail rows belong to
    /// the gateway, an organization or a team, never to a project or a user, so project and
    /// own-object reach adds nothing (fail closed) and `Nothing` reaches no row.
    pub fn of(scope: VisibleScope) -> Visibility {
        match scope {
            VisibleScope::Platform => Visibility {
                platform: true,
                ..Visibility::default()
            },
            VisibleScope::Orgs(orgs) => Visibility {
                orgs: orgs.into_iter().collect(),
                ..Visibility::default()
            },
            VisibleScope::Teams(teams) => Visibility {
                teams: teams.into_iter().collect(),
                ..Visibility::default()
            },
            VisibleScope::Scoped { orgs, teams, .. } => Visibility {
                platform: false,
                orgs: orgs.into_iter().collect(),
                teams: teams.into_iter().collect(),
            },
            VisibleScope::Projects(_) | VisibleScope::Own { .. } | VisibleScope::Nothing => {
                Visibility::default()
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorState {
    Active,
    Stalled,
    Misconfigured,
    DeferredUnlicensed,
}

/// Where a destination stands: its cursor against the log, its breaker and its dead letters.
#[derive(Debug, Clone, PartialEq)]
pub struct IntegrationStatus {
    pub enabled: bool,
    pub state: CursorState,
    pub cursor_seq: u64,
    pub watermark: u64,
    pub consecutive_failures: u32,
    pub breaker: litellm_domain::resilience::BreakerState,
    pub next_attempt_at: Timestamp,
    pub last_error: Option<String>,
    pub dlq_depth: u64,
    pub gaps: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportRun {
    pub integration_id: IntegrationId,
    pub window_start: Timestamp,
    pub window_end: Timestamp,
    pub status: String,
    pub rows: u64,
    pub started_at: Timestamp,
    pub finished_at: Option<Timestamp>,
}

/// Keyset position in the export list: newest window first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportCursor {
    pub window_start: Timestamp,
    pub integration_id: IntegrationId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Consent {
    pub org: OrgId,
    pub target_kind: ConsentTarget,
    pub target_id: ulid::Ulid,
    pub data_categories: Vec<DataCategory>,
    pub consented_at: Timestamp,
    pub consented_by: String,
}

/// What a consent target is, as its table says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsentTargetFacts {
    /// Owned by no organization, so a consent can matter.
    pub platform_level: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreateOutcome {
    Created,
    /// The idempotency key was used before with the same request: nothing was written.
    Replayed(IntegrationId),
}

/// What the management API reads and writes beyond [`IntegrationRepo`]: scope resolution from
/// the rows, tenant-visible lists, audited writes, destination status, the logging policies
/// and the plugin consents.
pub trait IntegrationAdminRepo: Send + Sync {
    /// The scope `r` names with the organization and team the rows say it belongs to; `None`
    /// when the row does not exist (or is deleted).
    fn resolve_scope(
        &self,
        r: ScopeRef,
    ) -> BoxFuture<'_, Result<Option<IntegrationScope>, RepoError>>;

    /// Up to `limit` destinations after `after`, by id, within `visible`. The internal consumer
    /// (`IntegrationKind::Internal`) is never part of a page, so a page is short only at the end.
    fn page<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<IntegrationId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<IntegrationRecord>, RepoError>>;

    /// Stores the destination with its cursor and the audit record in one transaction. With
    /// `idem`, the key's record is taken in the same transaction: a key already used with the
    /// same request answers `Replayed`, with another request `IdempotencyMismatch`.
    fn create_audited<'a>(
        &'a self,
        audit: &'a AuditEntry,
        rec: &'a IntegrationRecord,
        idem: Option<&'a IdempotencyKey>,
    ) -> BoxFuture<'a, Result<CreateOutcome, RepoError>>;

    fn update_audited<'a>(
        &'a self,
        audit: &'a AuditEntry,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn delete_audited<'a>(
        &'a self,
        audit: &'a AuditEntry,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// Sets the administrator's intent (`paused` or `active`) and bumps the version.
    fn set_enabled_audited<'a>(
        &'a self,
        audit: &'a AuditEntry,
        rec: &'a IntegrationRecord,
        enabled: bool,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// Records an audited action that changed nothing in this repository's tables.
    fn record_audit<'a>(
        &'a self,
        audit: &'a AuditEntry,
        action: &'static str,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn status(
        &self,
        id: IntegrationId,
    ) -> BoxFuture<'_, Result<Option<IntegrationStatus>, RepoError>>;

    /// Export runs of destinations within `visible`, newest window first.
    fn export_runs<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<ExportCursor>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<(ExportRun, IntegrationScope)>, RepoError>>;

    fn policy_owner(&self, r: PolicyRef) -> BoxFuture<'_, Result<Option<PolicyOwner>, RepoError>>;

    /// `None` when the row is missing, `Some(None)` when it has no policy of its own.
    fn policy(
        &self,
        r: PolicyRef,
    ) -> BoxFuture<'_, Result<Option<Option<LoggingPolicy>>, RepoError>>;

    /// Stores (or with `None` clears) the policy and bumps the organization's configuration
    /// revision in one transaction with the audit record. A key's policy lives on its lineage
    /// root.
    fn put_policy_audited<'a>(
        &'a self,
        audit: &'a AuditEntry,
        r: PolicyRef,
        owner: PolicyOwner,
        policy: Option<&'a LoggingPolicy>,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn consents<'a>(
        &'a self,
        visible: &'a Visibility,
    ) -> BoxFuture<'a, Result<Vec<Consent>, RepoError>>;

    fn consent_target(
        &self,
        kind: ConsentTarget,
        id: ulid::Ulid,
    ) -> BoxFuture<'_, Result<Option<ConsentTargetFacts>, RepoError>>;

    fn put_consent_audited<'a>(
        &'a self,
        audit: &'a AuditEntry,
        consent: &'a Consent,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn delete_consent_audited<'a>(
        &'a self,
        audit: &'a AuditEntry,
        org: OrgId,
        kind: ConsentTarget,
        id: ulid::Ulid,
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

/// A running export no instance has finished for this long is taken over by the next claim.
pub const EXPORT_CLAIM_STALE: Duration = Duration::from_secs(15 * 60);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExportStoreError {
    /// A newer leader was elected; nothing was written.
    #[error(transparent)]
    Fenced(JobError),
    #[error("database error: {0}")]
    Db(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportOutcome {
    Done { rows: u64 },
    Failed,
}

/// What taking a manual export request came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportRequested {
    Queued,
    Running,
}

/// Manual export requests, written by any instance and taken by the export job under its fence.
pub trait ExportRequestStore: Send + Sync {
    /// Queues a request for `id`, or says an export of it is running (a run not stale yet).
    fn request<'a>(
        &'a self,
        id: IntegrationId,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<ExportRequested, ExportStoreError>>;

    /// Removes and returns every queued request under the job's fence.
    fn take<'a>(
        &'a self,
        lease: &'a LeaderLease,
    ) -> BoxFuture<'a, Result<Vec<IntegrationId>, ExportStoreError>>;
}

/// The `export_runs` of scheduled destinations, one row per `(destination, window start)`.
pub trait ExportRunStore: Send + Sync {
    /// The latest run of the destination with status `done`, the high water of its exports.
    fn last_done<'a>(
        &'a self,
        id: IntegrationId,
    ) -> BoxFuture<'a, Result<Option<LastDone>, ExportStoreError>>;

    /// Takes the window for this instance under the job's fence: `true` when no run of it is
    /// done or in flight, `false` when it is done, or running and not stale. `refresh` also
    /// takes a done window (the open day is exported again for the same key).
    fn claim<'a>(
        &'a self,
        lease: &'a LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        refresh: bool,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<bool, ExportStoreError>>;

    /// Ends a claimed window under the job's fence.
    fn finish<'a>(
        &'a self,
        lease: &'a LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        outcome: ExportOutcome,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<(), ExportStoreError>>;
}

/// The usage rows of a window, from the organization rollups: one row per organization, day,
/// resource and provider. `orgs` restricts them to those organizations, `None` is every one.
pub trait ExportRowSource: Send + Sync {
    fn org_rows<'a>(
        &'a self,
        window: DayWindow,
        orgs: Option<&'a BTreeSet<OrgId>>,
    ) -> BoxFuture<'a, Result<Vec<ExportRow>, ExportStoreError>>;
}

/// Records the end of a request whose attempts all failed upstream, after the request is over.
/// Best effort like every usage record: a write that fails is reported to the caller, which logs
/// it and goes on, since the request itself already has its outcome.
pub trait RequestEndWriter: Send + Sync {
    fn write<'a>(
        &'a self,
        end: &'a litellm_domain::usage::event::RequestEnd,
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

/// One external log record that passed the request checks (design §8.19.5): its allowlisted
/// event metadata and the scope it names, still to be checked against the live tenancy rows.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalLogRecord {
    /// The record's position in the request.
    pub index: usize,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub metadata: serde_json::Value,
}

/// Why the scope of an external log record is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalScopeRefusal {
    /// The organization does not exist or is deleted.
    OrgUnknown,
    /// The team is not a live team of the organization.
    TeamUnknown,
}

/// Writes replayed external log records (`POST /v1/rust_control_plane/logs`).
pub trait ExternalLogRepo: Send + Sync {
    /// In one transaction: checks each record's scope, writes one `external_log` outbox row per
    /// accepted record, and one audit row `external_logs.ingest` with
    /// `{"processed", "failed"}`, where `failed` adds `refused_before` (the records the caller
    /// already refused) to the scope refusals. Returns the refused records by index.
    fn ingest(
        &self,
        audit: &AuditEntry,
        records: &[ExternalLogRecord],
        refused_before: usize,
    ) -> impl std::future::Future<Output = Result<Vec<(usize, ExternalScopeRefusal)>, RepoError>> + Send;
}
