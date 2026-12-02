//! The request priority queue of a model group (design §8.24.8): who waits, in which order, and
//! the wake-up that tells waiters a deployment may be free. Bounds are enforced where the entry
//! is accepted, so a refused request never occupies a place.

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::priority_queue::{QueueLimits, Refusal};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QueueError {
    #[error("the queue is unavailable")]
    Unavailable,
}

/// One waiting request. `member` is opaque: a request id and an instance id, never tenant text.
/// `principal` is the opaque id of the caller the per-principal cap counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueueEntry {
    pub group: ModelGroupId,
    pub member: String,
    pub principal: String,
}

/// The queue state lives in the store, shared by every instance; the trait is object safe so
/// the router holds it as `Arc<dyn PriorityQueue>`.
pub trait PriorityQueue: Send + Sync {
    /// Queues the entry with `score` (`domain::router::priority_queue::score`). The group bound
    /// and the principal bound are checked and the entry added in one atomic step; a refusal
    /// leaves nothing queued. The entry expires after `limits.member_ttl` if never removed.
    fn enqueue<'a>(
        &'a self,
        entry: &'a QueueEntry,
        score: u64,
        limits: &'a QueueLimits,
    ) -> BoxFuture<'a, Result<Result<(), Refusal>, QueueError>>;

    /// The zero-based place of the entry in its group queue, `None` when it is not queued.
    fn rank<'a>(&'a self, entry: &'a QueueEntry) -> BoxFuture<'a, Result<Option<u64>, QueueError>>;

    fn remove<'a>(&'a self, entry: &'a QueueEntry) -> BoxFuture<'a, Result<(), QueueError>>;

    /// Tells every instance that waits on `group` to look at its place now.
    fn notify<'a>(&'a self, group: ModelGroupId) -> BoxFuture<'a, ()>;

    /// A signal for each notification on `group` from now on. The stream ends when the
    /// connection is lost; the waiter's poll then carries on alone.
    fn subscribe<'a>(&'a self, group: ModelGroupId) -> BoxFuture<'a, BoxStream<'static, ()>>;
}
