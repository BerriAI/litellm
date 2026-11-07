//! Integration driver and storage ports (§8.19.3, §8.19.6): what a destination implements and
//! what the sequencer, delivery workers and the admin API read and write.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{CredentialId, EventId, InstanceId, IntegrationId, OrgId};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::resilience::BreakerSnapshot;
use litellm_util::secret::SecretValue;

use crate::egress::Egress;
use crate::jobs::{JobError, LeaderLease};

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
}

/// The fields a kind's configuration may carry, generated from the manifest (§8.19.6).
pub trait ConfigSchemas: Send + Sync {
    /// The path of the first field the kind's schema refuses.
    fn check(&self, kind: IntegrationKind, config: &serde_json::Value) -> Result<(), String>;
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
