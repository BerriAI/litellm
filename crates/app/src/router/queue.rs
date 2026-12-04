//! The request priority queue at work (design §8.24.8, scheduling dimension). A request that
//! finds every deployment cooling down or at capacity waits here, lower priority number first,
//! until it is at the head of its group's queue and a deployment takes it, or its request
//! budget ends.
//!
//! The queue of a group is shared by every request of the group by design; one principal can
//! hold only `max_per_principal` places, so no tenant can fill it. A request that would exceed a
//! bound is refused at once and never queued. A waiter that goes away for any reason (served,
//! timed out, cancelled, client gone) leaves the queue: the guard removes its place when dropped.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::priority_queue::{QueueLimits, Refusal, parse_priority, score};
use litellm_ports::priority_queue::{PriorityQueue, QueueEntry};

/// The queue and its bounds, as configured.
#[derive(Clone)]
pub struct QueueRuntime {
    pub queue: Arc<dyn PriorityQueue>,
    pub limits: QueueLimits,
    /// Names this instance inside a member id.
    pub instance: String,
    sequence: Arc<AtomicU64>,
}

/// Removes the waiter's place when it is dropped, whatever ended the wait.
pub(super) struct Place {
    queue: Arc<dyn PriorityQueue>,
    entry: QueueEntry,
}

impl Drop for Place {
    fn drop(&mut self) {
        let queue = Arc::clone(&self.queue);
        let entry = self.entry.clone();
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                if let Err(error) = queue.remove(&entry).await {
                    tracing::debug!(%error, "queue place not removed, its time to live clears it");
                }
            });
        }
    }
}

/// How one wait for the head of the queue ended.
pub(super) enum Turn {
    /// The request is at the head: try to route now.
    Head,
    /// The request budget ended first.
    TimedOut,
    /// The queue cannot be used (store down); the caller reports the original failure.
    Unavailable,
}

impl QueueRuntime {
    pub fn new(
        queue: Arc<dyn PriorityQueue>,
        limits: QueueLimits,
        instance: String,
    ) -> QueueRuntime {
        QueueRuntime {
            queue,
            limits,
            instance,
            sequence: Arc::new(AtomicU64::new(0)),
        }
    }

    /// A member id no other request of this instance has: the arrival time and a sequence.
    pub(super) fn next_member(&self, now_ms: u64) -> String {
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        format!("{now_ms:013x}{sequence:016x}")
    }

    pub(super) fn parse(
        &self,
        raw: Option<&str>,
        drop_params: bool,
    ) -> Result<u8, litellm_domain::router::priority_queue::PriorityError> {
        parse_priority(raw, self.limits.default_priority, drop_params)
    }

    /// Takes a place in `group`'s queue; `Err(refusal)` when a bound is reached, `Ok(None)` when
    /// the store is unavailable.
    pub(super) async fn enter(
        &self,
        group: ModelGroupId,
        principal: String,
        member: String,
        priority: u8,
        now_ms: u64,
    ) -> Result<Option<Place>, Refusal> {
        let entry = QueueEntry {
            group,
            member: format!("{member}.{}", self.instance),
            principal,
        };
        match self
            .queue
            .enqueue(&entry, score(priority, now_ms), &self.limits)
            .await
        {
            Ok(Ok(())) => Ok(Some(Place {
                queue: Arc::clone(&self.queue),
                entry,
            })),
            Ok(Err(refusal)) => Err(refusal),
            Err(error) => {
                tracing::warn!(%error, %group, "priority queue unavailable, the request is not queued");
                Ok(None)
            }
        }
    }

    /// Waits until `place` is at the head of its queue, a notification arrives and finds it
    /// there, or `budget` ends. Each wake-up and each poll (`limits.poll`, the fallback when a
    /// notification is lost) checks the place with one read.
    pub(super) async fn head(
        &self,
        place: &Place,
        wakes: &mut futures_util::stream::BoxStream<'static, ()>,
        budget: Duration,
    ) -> Turn {
        let deadline = tokio::time::Instant::now() + budget;
        loop {
            match self.queue.rank(&place.entry).await {
                Ok(Some(0)) => return Turn::Head,
                Ok(Some(_)) => {}
                Ok(None) => {
                    tracing::warn!("queue place lost, the wait ends");
                    return Turn::Unavailable;
                }
                Err(error) => {
                    tracing::warn!(%error, "priority queue unreadable, the wait ends");
                    return Turn::Unavailable;
                }
            }
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            if left.is_zero() {
                return Turn::TimedOut;
            }
            self.idle(wakes, left).await;
        }
    }

    pub(super) async fn subscribe(
        &self,
        group: ModelGroupId,
    ) -> futures_util::stream::BoxStream<'static, ()> {
        self.queue.subscribe(group).await
    }

    pub(super) async fn wake(&self, group: ModelGroupId) {
        self.queue.notify(group).await;
    }
}

impl QueueRuntime {
    /// Sleeps until a notification arrives or one poll period passes, at most `left`.
    pub(super) async fn idle(
        &self,
        wakes: &mut futures_util::stream::BoxStream<'static, ()>,
        left: Duration,
    ) {
        let pause = self.limits.poll.min(left);
        tokio::select! {
            _ = wakes.next() => {}
            () = tokio::time::sleep(pause) => {}
        }
    }
}
