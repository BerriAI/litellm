//! Locating the poison event of a rejected batch (design §8.19.3, "毒事件"): when a destination
//! refuses a batch without saying which event it dislikes, the batch is halved until single
//! events are known to be good or bad. A bad event is a dead letter, every other event is still
//! delivered, and a failure that says nothing about the events (a retryable or a configuration
//! error) stops the search with what was resolved so far.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::integrations::{DeliveryError, IntegrationEvent};

/// One send of a sub-batch to the destination. The caller owns lease renewal and the round
/// budget, so the search reaches the destination only through this trait.
pub trait Probe: Send {
    fn send<'a>(
        &'a mut self,
        events: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>>;
}

/// What the search resolved, as seqs in the order they were settled. Events missing from both
/// lists were not reached because the search stopped, which `retryable` or `refused` explains.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BisectOutcome {
    pub delivered: Vec<u64>,
    pub poisoned: Vec<u64>,
    pub retryable: bool,
    pub retry_after: Option<Duration>,
    pub refused: Option<&'static str>,
}

impl BisectOutcome {
    pub fn stopped(&self) -> bool {
        self.retryable || self.refused.is_some()
    }
}

/// Finds the poison events of `events`, a batch the destination refused as a whole with a
/// `PermanentEvent` that named no event. A failure of the whole batch is taken as known, so a
/// batch of n events with one bad one costs at most `ceil(log2 n) + 1` probes: the halves that
/// failed are searched down to the single event, the clean right-hand siblings met on the way
/// are sent once, together, at the end.
pub fn bisect<'a, P: Probe>(
    events: &'a [IntegrationEvent],
    probe: &'a mut P,
) -> BoxFuture<'a, BisectOutcome> {
    Box::pin(async move {
        let mut search = Search {
            probe,
            out: BisectOutcome::default(),
            deferred: Vec::new(),
        };
        search.locate(events).await;
        search.settle_deferred().await;
        search.out
    })
}

struct Search<'p, P> {
    probe: &'p mut P,
    out: BisectOutcome,
    /// Right-hand halves whose state is not known yet, in the order they were set aside.
    deferred: Vec<IntegrationEvent>,
}

/// How one probe ended, as far as the search is concerned.
enum Verdict {
    Delivered,
    Poison(Option<usize>),
    Stop,
}

impl<P: Probe> Search<'_, P> {
    async fn send(&mut self, events: &[IntegrationEvent]) -> Verdict {
        match self.probe.send(events).await {
            Ok(()) => Verdict::Delivered,
            Err(DeliveryError::PermanentEvent { index }) => Verdict::Poison(index),
            Err(DeliveryError::Retryable { retry_after }) => {
                self.out.retryable = true;
                self.out.retry_after = retry_after;
                Verdict::Stop
            }
            Err(DeliveryError::PermanentBatch { reason }) => {
                self.out.refused = Some(reason);
                Verdict::Stop
            }
        }
    }

    fn deliver(&mut self, events: &[IntegrationEvent]) {
        self.out.delivered.extend(events.iter().map(|e| e.seq));
    }

    /// `events` is known to fail as a whole and the destination did not say which event is bad.
    fn locate<'s>(&'s mut self, events: &'s [IntegrationEvent]) -> BoxFuture<'s, ()> {
        Box::pin(async move {
            if self.out.stopped() {
                return;
            }
            let [only] = events else {
                self.split(events).await;
                return;
            };
            self.out.poisoned.push(only.seq);
        })
    }

    async fn split(&mut self, events: &[IntegrationEvent]) {
        let (left, right) = events.split_at(events.len() / 2);
        match self.send(left).await {
            Verdict::Delivered => {
                self.deliver(left);
                self.locate(right).await;
            }
            Verdict::Poison(index) => {
                self.reject(left, index).await;
                self.deferred.extend_from_slice(right);
            }
            Verdict::Stop => {}
        }
    }

    /// `events` failed with `PermanentEvent { index }`: a named event is bad and the rest is
    /// sent again, otherwise the bad one is searched for.
    async fn reject(&mut self, events: &[IntegrationEvent], index: Option<usize>) {
        match index.and_then(|i| events.get(i).map(|event| (i, event.seq))) {
            Some((i, seq)) => {
                self.out.poisoned.push(seq);
                let rest: Vec<IntegrationEvent> = events
                    .iter()
                    .enumerate()
                    .filter(|(at, _)| *at != i)
                    .map(|(_, event)| event.clone())
                    .collect();
                self.resend(rest).await;
            }
            None => self.locate(events).await,
        }
    }

    /// Sends events whose state is unknown; a failure sends them to [`Search::reject`].
    fn resend(&mut self, events: Vec<IntegrationEvent>) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            if events.is_empty() || self.out.stopped() {
                return;
            }
            match self.send(&events).await {
                Verdict::Delivered => self.deliver(&events),
                Verdict::Poison(index) => self.reject(&events, index).await,
                Verdict::Stop => {}
            }
        })
    }

    /// Sends the set-aside halves together; a failure there can set aside halves again.
    async fn settle_deferred(&mut self) {
        while !self.deferred.is_empty() && !self.out.stopped() {
            let mut rest = std::mem::take(&mut self.deferred);
            rest.sort_by_key(|event| event.seq);
            self.resend(rest).await;
        }
    }
}
