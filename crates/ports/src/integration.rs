//! Integration driver and storage ports (§8.19.3, §8.19.6): what a destination implements and
//! what the sequencer, delivery workers and the admin API read and write.

use std::collections::BTreeMap;
use std::fmt;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{EventId, InstanceId, IntegrationId};
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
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

/// Proof of a cursor lease. `advance`, `fail` and `release` check `lease_epoch` against the
/// stored one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClaimedCursor {
    pub integration_id: IntegrationId,
    pub cursor_seq: u64,
    pub lease_epoch: u64,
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
    #[error("database error: {0}")]
    Db(String),
}

pub trait CursorRepo: Send + Sync {
    fn claim(
        &self,
        instance: InstanceId,
        slots: u32,
        now: Timestamp,
    ) -> BoxFuture<'_, Result<Vec<ClaimedCursor>, CursorError>>;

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

    fn release<'a>(&'a self, c: &'a ClaimedCursor) -> BoxFuture<'a, Result<(), CursorError>>;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RepoError {
    #[error("not found")]
    NotFound,
    #[error("database error: {0}")]
    Db(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlqEntry {
    pub seq: u64,
    pub event_id: EventId,
    pub reason: String,
    pub parked_at: Timestamp,
}

pub trait DlqRepo: Send + Sync {
    fn park<'a>(
        &'a self,
        integration: IntegrationId,
        entry: &'a DlqEntry,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn list(
        &self,
        integration: IntegrationId,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<DlqEntry>, RepoError>>;

    fn remove(&self, integration: IntegrationId, seq: u64) -> BoxFuture<'_, Result<(), RepoError>>;
}

/// The seq range `[from_seq, to_seq]` retention dropped before a destination consumed it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gap {
    pub from_seq: u64,
    pub to_seq: u64,
    pub recorded_at: Timestamp,
}

pub trait GapRepo: Send + Sync {
    fn record(&self, integration: IntegrationId, gap: Gap) -> BoxFuture<'_, Result<(), RepoError>>;

    fn list(&self, integration: IntegrationId) -> BoxFuture<'_, Result<Vec<Gap>, RepoError>>;
}

/// A stored destination; `secret_refs` maps a secret name to its `secret://` reference.
#[derive(Debug, Clone, PartialEq)]
pub struct IntegrationRecord {
    pub id: IntegrationId,
    pub kind: IntegrationKind,
    pub scope: IntegrationScope,
    pub enabled: bool,
    pub config: serde_json::Value,
    pub secret_refs: BTreeMap<String, String>,
}

pub trait IntegrationRepo: Send + Sync {
    fn create<'a>(&'a self, rec: &'a IntegrationRecord) -> BoxFuture<'a, Result<(), RepoError>>;

    fn by_id(
        &self,
        id: IntegrationId,
    ) -> BoxFuture<'_, Result<Option<IntegrationRecord>, RepoError>>;

    fn list(&self) -> BoxFuture<'_, Result<Vec<IntegrationRecord>, RepoError>>;

    fn update<'a>(&'a self, rec: &'a IntegrationRecord) -> BoxFuture<'a, Result<(), RepoError>>;

    fn delete(&self, id: IntegrationId) -> BoxFuture<'_, Result<(), RepoError>>;
}
