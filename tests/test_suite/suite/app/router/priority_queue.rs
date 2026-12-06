//! The request priority queue at work (design §8.24.8) over a real Redis: only an empty
//! candidate set queues, the request budget bounds the wait, a cancelled request leaves, and
//! the bounds refuse without queueing.

use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_app::router::queue::QueueRuntime;
use litellm_app::router::{RouteDecision, RouteRequest, RouterError};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::priority_queue::QueueLimits;
use litellm_infra_redis::{KeySpace, RedisPriorityQueue};
use tokio::sync::mpsc;

use super::fixture::{Fx, World, ask, within};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

fn limits(max_len: usize, max_per_principal: usize) -> QueueLimits {
    QueueLimits {
        max_len,
        max_per_principal,
        member_ttl: Duration::from_secs(30),
        poll: Duration::from_millis(50),
        default_priority: 5,
    }
}

async fn queued(mut fx: Fx, limits: QueueLimits) -> Fx {
    let queue = RedisPriorityQueue::new(connect(&fx.redis).await, KeySpace::new(fx.redis.prefix()));
    fx.router = fx.router.with_priority_queue(QueueRuntime::new(
        Arc::new(queue),
        limits,
        "test".to_owned(),
    ));
    fx
}

async fn wait(
    fx: &Fx,
    group: ModelGroupId,
    budget_ms: u64,
    priority: Option<&str>,
    drop_params: bool,
) -> Result<RouteDecision, RouterError> {
    let request = ask(group);
    fx.router
        .route_queued(
            &RouteRequest {
                principal: &fx.principal,
                group: request.group.clone(),
                protocol: request.protocol,
                controls: &request.controls,
                continuity: None,
                origin: None,
                affinity: None,
                estimated_tokens: 1,
                budget: within(budget_ms),
                tags: Vec::new(),
                user_agent: None,
                region: None,
                lar1: None,
                excluded: &request.excluded,
                resources: &request.resources,
            },
            None,
            priority,
            drop_params,
        )
        .await
}

#[tokio::test]
async fn request_enters_the_queue_only_when_the_candidate_set_is_empty() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let fx = queued(w.start("router_queue_empty_only").await, limits(1, 1)).await;

        let served = wait(&fx, g, 1_000, None, false).await.unwrap();
        assert_eq!((served.deployment.id, served.prioritized), (only, false));
        drop(served);

        fx.cool(only, 60_000).await;
        // The view caches a key's state for 1 s (design §8.3 cooldown, line 1740), so a cooldown written
        // straight to the store after the first read becomes visible once that cache expires.
        tokio::time::sleep(Duration::from_millis(1_100)).await;
        let started = Instant::now();
        let refused = wait(&fx, g, 300, None, false).await;
        assert!(
            matches!(&refused, Err(RouterError::Unavailable(u)) if u.status == 429),
            "{refused:?}"
        );
        // The wait was the request budget, not an immediate refusal.
        assert!(started.elapsed() >= Duration::from_millis(250));
    })
    .await;
}

#[tokio::test]
async fn wait_counts_against_the_request_budget_and_timeout_is_429_with_retry_after() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let fx = queued(w.start("router_queue_budget").await, limits(10, 10)).await;
        fx.cool(only, 60_000).await;
        let started = Instant::now();
        let outcome = wait(&fx, g, 400, None, false).await;
        let elapsed = started.elapsed();
        let Err(RouterError::Unavailable(refusal)) = outcome else {
            panic!("expected the 429 of the original refusal");
        };
        assert_eq!(refusal.status, 429);
        assert!(refusal.retry_after_s >= 1, "Retry-After is set");
        assert!(
            elapsed < Duration::from_secs(3),
            "the budget bounded the wait: {elapsed:?}"
        );
    })
    .await;
}

#[tokio::test]
async fn lower_priority_number_is_served_first_when_a_deployment_recovers() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let fx = Arc::new(queued(w.start("router_queue_order").await, limits(10, 10)).await);
        fx.cool(only, 700).await;
        let (done, mut finished) = mpsc::unbounded_channel();
        for (label, priority) in [("background", "200"), ("urgent", "0")] {
            let (fx, done) = (Arc::clone(&fx), done.clone());
            tokio::spawn(async move {
                let outcome = wait(&fx, g, 4_000, Some(priority), false).await;
                if done.send((label, outcome.is_ok())).is_err() {
                    // The test stopped listening: nothing is left to report.
                    return;
                }
                drop(outcome);
            });
            // Arrival order is background first.
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let first = tokio::time::timeout(Duration::from_secs(5), finished.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first, ("urgent", true));
    })
    .await;
}

#[tokio::test]
async fn group_queue_cap_and_per_principal_cap_reject_with_429_without_enqueueing() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let fx = Arc::new(queued(w.start("router_queue_caps").await, limits(5, 1)).await);
        fx.cool(only, 60_000).await;
        let first = {
            let fx = Arc::clone(&fx);
            tokio::spawn(async move { wait(&fx, g, 1_500, None, false).await.map(drop) })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        // The same principal already holds its one place: refused at once, nothing queued.
        let started = Instant::now();
        let second = wait(&fx, g, 1_000, None, false).await;
        assert!(matches!(second, Err(RouterError::QueueFull { .. })));
        assert!(started.elapsed() < Duration::from_millis(500));
        assert!(matches!(
            first.await.unwrap(),
            Err(RouterError::Unavailable(u)) if u.status == 429
        ));
    })
    .await;
}

#[tokio::test]
async fn client_cancel_removes_the_member_from_the_queue() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let fx = Arc::new(queued(w.start("router_queue_cancel").await, limits(1, 1)).await);
        fx.cool(only, 60_000).await;
        let waiting = {
            let fx = Arc::clone(&fx);
            tokio::spawn(async move { wait(&fx, g, 5_000, None, false).await.map(drop) })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        waiting.abort();
        drop(waiting.await);
        tokio::time::sleep(Duration::from_millis(300)).await;
        // The single place is free again: the next request waits instead of being refused.
        let next = wait(&fx, g, 300, None, false).await;
        assert!(matches!(next, Err(RouterError::Unavailable(u)) if u.status == 429));
    })
    .await;
}

#[tokio::test]
async fn invalid_priority_uses_the_default_under_drop_params_else_400() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let fx = queued(w.start("router_queue_priority").await, limits(10, 10)).await;
        fx.cool(only, 60_000).await;
        let refused = wait(&fx, g, 300, Some("999"), false).await;
        assert!(matches!(refused, Err(RouterError::InvalidPriority)));
        let defaulted = wait(&fx, g, 300, Some("999"), true).await;
        assert!(matches!(defaulted, Err(RouterError::Unavailable(u)) if u.status == 429));
    })
    .await;
}

#[tokio::test]
async fn org_private_group_queue_contains_only_that_orgs_requests() {
    bounded(async {
        let mut w = World::new();
        let org = w.org;
        let private = w.private_group(Some(org), "private");
        let only = w.deployment(private, "openai");
        let shared = w.group("shared", Default::default());
        w.deployment(shared, "openai");
        let fx = queued(w.start("router_queue_private").await, limits(10, 10)).await;
        fx.cool(only, 60_000).await;
        // A queue is per group: the other group serves at once while the private one waits.
        assert!(wait(&fx, shared, 1_000, None, false).await.is_ok());
        let started = Instant::now();
        let waited = wait(&fx, private, 300, None, false).await;
        assert!(matches!(waited, Err(RouterError::Unavailable(u)) if u.status == 429));
        assert!(started.elapsed() >= Duration::from_millis(250));
    })
    .await;
}

/// A queue whose wake-up never arrives, so only the waiter's poll can move it.
struct Mute(RedisPriorityQueue);

impl litellm_ports::priority_queue::PriorityQueue for Mute {
    fn enqueue<'a>(
        &'a self,
        entry: &'a litellm_ports::priority_queue::QueueEntry,
        score: u64,
        limits: &'a QueueLimits,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<
            Result<(), litellm_domain::router::priority_queue::Refusal>,
            litellm_ports::priority_queue::QueueError,
        >,
    > {
        self.0.enqueue(entry, score, limits)
    }

    fn rank<'a>(
        &'a self,
        entry: &'a litellm_ports::priority_queue::QueueEntry,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<Option<u64>, litellm_ports::priority_queue::QueueError>,
    > {
        self.0.rank(entry)
    }

    fn remove<'a>(
        &'a self,
        entry: &'a litellm_ports::priority_queue::QueueEntry,
    ) -> futures_util::future::BoxFuture<'a, Result<(), litellm_ports::priority_queue::QueueError>>
    {
        self.0.remove(entry)
    }

    fn notify<'a>(&'a self, _: ModelGroupId) -> futures_util::future::BoxFuture<'a, ()> {
        Box::pin(async {})
    }

    fn subscribe<'a>(
        &'a self,
        _: ModelGroupId,
    ) -> futures_util::future::BoxFuture<'a, futures_util::stream::BoxStream<'static, ()>> {
        use futures_util::StreamExt;
        Box::pin(async { futures_util::stream::pending().boxed() })
    }
}

#[tokio::test]
async fn polling_is_the_50ms_fallback_when_no_wake_notification_arrives() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let mut fx = w.start("router_queue_poll_fallback").await;
        let inner =
            RedisPriorityQueue::new(connect(&fx.redis).await, KeySpace::new(fx.redis.prefix()));
        fx.router = fx.router.with_priority_queue(QueueRuntime::new(
            Arc::new(Mute(inner)),
            limits(10, 10),
            "test".to_owned(),
        ));
        fx.cool(only, 500).await;
        let started = Instant::now();
        let served = wait(&fx, g, 4_000, None, false).await;
        let elapsed = started.elapsed();
        assert!(served.is_ok(), "served once the cooldown ended");
        // No notification, so the wait ended on a poll: shortly after the cooldown, far before
        // the request budget.
        assert!(elapsed >= Duration::from_millis(400), "{elapsed:?}");
        assert!(elapsed < Duration::from_millis(1_500), "{elapsed:?}");
    })
    .await;
}

#[tokio::test]
async fn a_head_blocked_by_its_own_constraints_does_not_stall_a_satisfiable_waiter() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let gold = w.deployment_with(g, "openai", |row| row.tags = vec!["gold".to_owned()]);
        let silver = w.deployment_with(g, "openai", |row| row.tags = vec!["silver".to_owned()]);
        let fx = Arc::new(queued(w.start("router_queue_blocked_head").await, limits(10, 10)).await);
        fx.cool(gold, 60_000).await;
        fx.cool(silver, 600).await;
        let tagged = |fx: Arc<Fx>, tag: &'static str, priority: &'static str| {
            tokio::spawn(async move {
                let request = ask(g);
                let outcome = fx
                    .router
                    .route_queued(
                        &RouteRequest {
                            principal: &fx.principal,
                            group: request.group.clone(),
                            protocol: request.protocol,
                            controls: &request.controls,
                            continuity: None,
                            origin: None,
                            affinity: None,
                            estimated_tokens: 1,
                            budget: within(5_000),
                            tags: vec![tag.to_owned()],
                            user_agent: None,
                            region: None,
                            lar1: None,
                            excluded: &request.excluded,
                            resources: &request.resources,
                        },
                        None,
                        Some(priority),
                        false,
                    )
                    .await;
                outcome.map(|decision| decision.deployment.id)
            })
        };
        // The gold request has the better priority and heads the queue, but only the cooling
        // gold deployment can serve it.
        let blocked = tagged(Arc::clone(&fx), "gold", "0");
        tokio::time::sleep(Duration::from_millis(100)).await;
        let satisfiable = tagged(Arc::clone(&fx), "silver", "200");
        let served = tokio::time::timeout(Duration::from_secs(3), satisfiable)
            .await
            .expect("the satisfiable waiter is not stalled behind the blocked head")
            .unwrap();
        assert_eq!(served.unwrap(), silver);
        // The blocked head left with the 429 of its own constraints.
        let left = blocked.await.unwrap();
        assert!(matches!(left, Err(RouterError::Unavailable(u)) if u.status == 429));
    })
    .await;
}

#[tokio::test]
async fn an_entry_left_by_a_crashed_instance_expires_and_does_not_hold_the_head() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let fx = Arc::new(queued(w.start("router_queue_stale_head").await, limits(10, 10)).await);
        fx.cool(only, 800).await;
        // A crashed instance left a head entry with a short time to live.
        let stale_queue =
            RedisPriorityQueue::new(connect(&fx.redis).await, KeySpace::new(fx.redis.prefix()));
        let stale = litellm_ports::priority_queue::QueueEntry {
            group: g,
            member: "crashed.instance".to_owned(),
            principal: "ghost".to_owned(),
        };
        let short = QueueLimits {
            member_ttl: Duration::from_millis(300),
            ..limits(10, 10)
        };
        use litellm_ports::priority_queue::PriorityQueue;
        stale_queue
            .enqueue(
                &stale,
                litellm_domain::router::priority_queue::score(0, 1),
                &short,
            )
            .await
            .unwrap()
            .unwrap();
        // A live waiter with a worse priority sits behind it until it expires.
        let served = wait(&fx, g, 4_000, Some("200"), false).await;
        assert!(served.is_ok(), "the expired entry did not hold the head");
    })
    .await;
}
