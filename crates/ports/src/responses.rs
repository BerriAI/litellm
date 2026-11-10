//! Stored Responses (design §8.15): the team-scoped item store and the `responses` rows.
//!
//! Item bodies and the response envelope are sealed under the team data key by the application
//! layer; this port only stores and returns opaque bytes. The `FOR SHARE` lock on a parent
//! response during a continuation is not here: it runs inside the admission transaction.

use std::fmt;
use std::future::Future;
use std::time::Duration;

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use jiff::Timestamp;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, ModelGroupId, ResponseId, ServiceAccountId, TeamId,
    UserId,
};
use litellm_domain::responses::{ItemHash, Owner, ResponseProtocol, Viewer};
use litellm_domain::state::response::{ResponseEvent, ResponseState};

use crate::jobs::{JobError, LeaderLease};

/// Ciphertext produced by the application layer. `Debug` shows the length only.
#[derive(Clone, PartialEq, Eq)]
pub struct SealedBytes(Vec<u8>);

impl SealedBytes {
    pub fn new(bytes: Vec<u8>) -> SealedBytes {
        SealedBytes(bytes)
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.0
    }
}

impl fmt::Debug for SealedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SealedBytes(<{} bytes>)", self.0.len())
    }
}

/// A background Response admitted and waiting for its executor: written as a `queued` row by the
/// admission transaction (`AdmitEffect::InsertQueuedResponse`), with the envelope it is polled
/// with and no output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewResponseRow {
    pub id: ResponseId,
    pub team: TeamId,
    pub user: Option<UserId>,
    pub service_account: Option<ServiceAccountId>,
    pub key: ApiKeyId,
    pub model_group: ModelGroupId,
    pub previous_response: Option<ResponseId>,
    pub depth: u32,
    pub protocol: ResponseProtocol,
    pub input_snapshot: Vec<ItemHash>,
    /// The `queued` envelope the resource is polled with until it ends, sealed.
    pub envelope: SealedBytes,
    pub created_at: Timestamp,
    pub expires_at: Timestamp,
}

/// A Response in a stored terminal state, as written by the settlement transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponseRecord {
    pub id: ResponseId,
    pub team: TeamId,
    pub user: Option<UserId>,
    pub service_account: Option<ServiceAccountId>,
    pub key: ApiKeyId,
    pub model_group: ModelGroupId,
    pub origin_deployment: Option<DeploymentId>,
    pub previous_response: Option<ResponseId>,
    pub depth: u32,
    pub protocol: ResponseProtocol,
    pub background: bool,
    /// `Completed`, `Failed`, `Incomplete` or `Cancelled`.
    pub status: ResponseState,
    pub input_snapshot: Vec<ItemHash>,
    pub output_items: Vec<ItemHash>,
    pub envelope: SealedBytes,
    pub usage: Option<serde_json::Value>,
    pub created_at: Timestamp,
    pub expires_at: Timestamp,
}

/// A stored `responses` row; `status` is the stored value (never `Deleted` or `Expired`, see
/// `litellm_domain::responses::effective_state`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseRow {
    pub id: ResponseId,
    pub owner: Owner,
    pub key: ApiKeyId,
    pub model_group: ModelGroupId,
    pub origin_deployment: Option<DeploymentId>,
    pub previous_response: Option<ResponseId>,
    pub depth: u32,
    pub protocol: ResponseProtocol,
    pub background: bool,
    pub status: ResponseState,
    pub cancel_requested_at: Option<Timestamp>,
    pub input_snapshot: Vec<ItemHash>,
    pub output_items: Vec<ItemHash>,
    pub envelope: Option<SealedBytes>,
    pub usage: Option<serde_json::Value>,
    pub created_at: Timestamp,
    pub expires_at: Timestamp,
    pub deleted_at: Option<Timestamp>,
    pub version: u64,
}

/// A provider-stored conversation the gateway has seen: who first used it and through which
/// credential, so later requests for it stay in that credential's continuity domain (§8.18.4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConversationRow {
    pub owner: Owner,
    pub credential: CredentialId,
}

/// The first use of a conversation, as the settlement transaction records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationRecord {
    pub id: String,
    pub team: TeamId,
    pub user: Option<UserId>,
    pub service_account: Option<ServiceAccountId>,
    pub credential: CredentialId,
}

/// One event of a background Response, as it was sent to a reader: `seq` is the gateway's own
/// dense `sequence_number`, the payload is sealed under the team data key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventRow {
    pub seq: u64,
    pub event_type: String,
    pub payload: SealedBytes,
}

/// How a generating resource ends without a settlement (the executor was lost, a cancel went
/// unanswered, the response never opened): the lifecycle event, the output the persisted events
/// fold to and the sealed envelope that says why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationEnd {
    pub event: ResponseEvent,
    /// The version the caller read; `None` accepts any version of a generating row.
    pub expected_version: Option<u64>,
    pub output_items: Vec<ItemHash>,
    pub envelope: SealedBytes,
}

/// The channel a cancel request is announced on (`pg_notify`, design §8.18.4.1); the payload is
/// the response id.
pub const CANCEL_CHANNEL: &str = "litellm_bg_cancel";

/// The cancel requests announced on [`CANCEL_CHANNEL`], as one instance hears them.
pub trait CancelSubscription: Send {
    /// The next response whose cancellation was requested; `None` once the subscription is lost
    /// (the caller subscribes again).
    fn next(&mut self) -> impl Future<Output = Option<ResponseId>> + Send;
}

/// The wake-up of the readers of a background Response (design §8.18.4.1): the executor says how
/// far the persisted events reach, a follower then reads the increment from PostgreSQL. Only the
/// highest `seq` travels, never a body, and a lost wake-up costs at most one polling period.
pub trait EventWake: Send + Sync {
    /// Announces that events up to `max_seq` are persisted; best effort.
    fn publish<'a>(&'a self, id: &'a ResponseId, max_seq: u64) -> BoxFuture<'a, ()>;

    /// The announcements for `id` from now on; empty when the channel is unavailable, so that the
    /// follower falls back to polling.
    fn subscribe<'a>(&'a self, id: &'a ResponseId) -> BoxFuture<'a, BoxStream<'static, u64>>;
}

/// What [`ResponseRepo::persist_terminal`] did with the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistOutcome {
    Saved,
    /// The row already held a stored terminal state, so nothing was overwritten.
    AlreadySaved,
}

/// What [`ResponseRepo::soft_delete`] found. `NotFound` covers every case the viewer must not
/// tell apart (missing, deleted, expired, foreign).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteOutcome {
    Deleted,
    NotFound,
    /// The viewer may address it, but generation is still running.
    StillGenerating,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResponseStoreError {
    #[error("database error: {0}")]
    Db(String),
    #[error("item {0} is not stored for the team")]
    ItemMissing(ItemHash),
    #[error("stored response data is unreadable: {0}")]
    Corrupt(String),
    /// A sweep ran under a stale leader epoch and wrote nothing.
    #[error("{0}")]
    Fenced(JobError),
}

pub trait ResponseRepo: Send + Sync {
    /// Stores the items of `team` that are not stored yet (`ON CONFLICT DO NOTHING`); returns how
    /// many were new.
    fn insert_items(
        &self,
        team: TeamId,
        items: &[(ItemHash, SealedBytes)],
    ) -> impl Future<Output = Result<u64, ResponseStoreError>> + Send;

    /// The bodies of `hashes` in the order given (a repeated hash repeats its body), one query.
    /// A hash the team does not hold is `ItemMissing`.
    fn load_items(
        &self,
        team: TeamId,
        hashes: &[ItemHash],
    ) -> impl Future<Output = Result<Vec<SealedBytes>, ResponseStoreError>> + Send;

    fn get(
        &self,
        id: &ResponseId,
    ) -> impl Future<Output = Result<Option<ResponseRow>, ResponseStoreError>> + Send;

    /// Writes a terminal state by id: inserts the row, or completes a `queued` or `in_progress`
    /// background row. A row that already holds a stored terminal state is left untouched.
    fn persist_terminal(
        &self,
        record: &ResponseRecord,
    ) -> impl Future<Output = Result<PersistOutcome, ResponseStoreError>> + Send;

    /// Soft-deletes a stored terminal resource the viewer may address. The row lock it takes
    /// waits for an admission that holds the parent `FOR SHARE`.
    fn soft_delete(
        &self,
        id: &ResponseId,
        viewer: &Viewer,
        now: Timestamp,
    ) -> impl Future<Output = Result<DeleteOutcome, ResponseStoreError>> + Send;

    /// The conversation `id` as first used, `None` when the gateway has not seen it.
    fn get_conversation(
        &self,
        id: &str,
    ) -> impl Future<Output = Result<Option<ConversationRow>, ResponseStoreError>> + Send;

    /// Removes up to `batch` terminal rows that are deleted or past `expires_at`; returns the
    /// count. Fenced by `lease`: a deposed leader writes nothing.
    fn sweep_expired(
        &self,
        lease: &LeaderLease,
        batch: usize,
        now: Timestamp,
    ) -> impl Future<Output = Result<usize, ResponseStoreError>> + Send;

    /// Mark-and-sweep without reference counts: removes up to `batch` items older than `grace`
    /// that no live (undeleted, unexpired) response of the team references; returns the count.
    fn sweep_items(
        &self,
        lease: &LeaderLease,
        batch: usize,
        grace: Duration,
        now: Timestamp,
    ) -> impl Future<Output = Result<usize, ResponseStoreError>> + Send;

    /// Removes up to `batch` residual events of responses in a stored terminal state.
    fn delete_terminal_events(
        &self,
        lease: &LeaderLease,
        batch: usize,
    ) -> impl Future<Output = Result<usize, ResponseStoreError>> + Send;

    /// The owner of a response that is still being generated by a call whose resource does not
    /// exist yet: an operation of the ledger that carries `id` (`AdmitEffect::BindResponse`) and
    /// has not ended. `None` for every other id.
    fn in_flight_owner(
        &self,
        id: &ResponseId,
    ) -> impl Future<Output = Result<Option<Owner>, ResponseStoreError>> + Send;

    /// Appends `events` to a generating response; `first_content` also moves a `queued` row to
    /// `in_progress` in the same transaction. Returns how many events were written: none when
    /// the response already has a stored terminal state (a late executor writes nothing).
    fn append_events(
        &self,
        id: &ResponseId,
        events: &[EventRow],
        first_content: bool,
    ) -> impl Future<Output = Result<u64, ResponseStoreError>> + Send;

    /// The events with `seq` above `after` (all of them for `None`), in order, at most `limit`.
    fn events_after(
        &self,
        id: &ResponseId,
        after: Option<u64>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<EventRow>, ResponseStoreError>> + Send;

    /// Records a cancel request on a generating background response and announces it on
    /// [`CANCEL_CHANNEL`] in the same transaction; false when the response is not generating.
    fn request_cancel(
        &self,
        id: &ResponseId,
    ) -> impl Future<Output = Result<bool, ResponseStoreError>> + Send;

    /// Moves a generating response to the terminal state the event leads to; false when the row
    /// is no longer generating, the version moved on, or the lifecycle refuses the event.
    fn end_generation(
        &self,
        id: &ResponseId,
        end: GenerationEnd,
    ) -> impl Future<Output = Result<bool, ResponseStoreError>> + Send;

    /// At most `limit` generating responses whose cancel request is older than `older_than`
    /// (by the database clock), oldest first.
    fn cancel_overdue(
        &self,
        older_than: Duration,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<ResponseRow>, ResponseStoreError>> + Send;
}
