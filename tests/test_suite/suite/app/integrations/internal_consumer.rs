//! Internal consumers on the real event log, cursors and leases (plan Task 62, design §8.19.5,
//! §8.22.1): they run under the destinations' lease, cursor and retry rules, no request can leave
//! them out, and they read content only after the request's masks were applied.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::SystemClock;
use litellm_app::alerting::{AlertRouter, ChannelSender, RetryPolicy};
use litellm_app::integrations::{InternalConsumer, ensure_internal_consumer, internal_consumer_id};
use litellm_domain::alerting::{AlertRoute, AlertType, Silence};
use litellm_domain::ids::ChannelId;
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventContent, EventKind, IntegrationEvent, IntegrationKind,
};
use litellm_domain::usage::event::EventControls;
use litellm_infra_postgres::alerting::PgAlerts;
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_ports::alerting::{AlertDelivery, AlertRepo, AlertStateRow, ChannelRow};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{
    EventLogError, EventLogRepo, IntegrationRepo, RangeQuery, RepoError, SequenceOutcome,
};
use litellm_ports::jobs::LeaderLease;
use litellm_test_suite::fake_destination::FakeDestination;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::delivery::{Env, Rig, Running, WIDE, org_scope, setup};
use super::request_controls::{log_audit, log_usage};
use crate::support::bounded;

struct Recording {
    name: &'static str,
    kinds: &'static [EventKind],
    seen: Mutex<Vec<IntegrationEvent>>,
    failures: AtomicU32,
}

impl Recording {
    fn new(name: &'static str, kinds: &'static [EventKind]) -> Arc<Recording> {
        Arc::new(Recording {
            name,
            kinds,
            seen: Mutex::new(Vec::new()),
            failures: AtomicU32::new(0),
        })
    }

    fn failing(self: Arc<Self>, times: u32) -> Arc<Self> {
        self.failures.store(times, Ordering::SeqCst);
        self
    }

    fn events(&self) -> Vec<IntegrationEvent> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn seqs(&self) -> BTreeSet<u64> {
        self.events().iter().map(|event| event.seq).collect()
    }
}

impl InternalConsumer for Recording {
    fn name(&self) -> &'static str {
        self.name
    }

    fn consumes(&self) -> &'static [EventKind] {
        self.kinds
    }

    fn handle<'a>(
        &'a self,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            if self
                .failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
            {
                return Err(DeliveryError::Retryable { retry_after: None });
            }
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(batch);
            Ok(())
        })
    }
}

const EVERYTHING: &[EventKind] = &[
    EventKind::Usage,
    EventKind::UsageFailed,
    EventKind::AdminAudit,
    EventKind::Ops,
];

fn run<E: EventLogRepo + 'static>(
    worker: Arc<litellm_app::integrations::DeliveryWorker<E, PgI, PgI, PgI>>,
) -> Running {
    let shutdown = CancellationToken::new();
    let signal = shutdown.clone();
    let task = tokio::spawn(worker.run(signal));
    Running { shutdown, task }
}

type PgI = litellm_infra_postgres::integrations::PgIntegrations;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn runs_with_the_same_lease_and_cursor_rules_as_destinations() {
    bounded(async {
        let env = setup("internal_lease_cursor").await;
        let consumer = Recording::new("probe", EVERYTHING);
        let id = ensure_internal_consumer(&env.repo(), consumer.as_ref())
            .await
            .unwrap();
        env.log_events(1, 5, None, false, false).await;
        let first = run(env.worker(Rig::new(WIDE).internal(vec![consumer.clone()])));
        let second = run(env.worker(Rig::new(WIDE).internal(vec![consumer.clone()])));
        env.wait_cursor(id, 5).await;
        first.stop().await;
        second.stop().await;

        let seen: Vec<u64> = consumer.events().iter().map(|event| event.seq).collect();
        assert_eq!(
            seen,
            vec![1, 2, 3, 4, 5],
            "two instances share one cursor, each event is handled once and in order"
        );
        let row = env.cursor(id).await;
        assert_eq!(row.consecutive_failures, 0);
        assert!(!row.leased, "the lease is released after the round");
        assert!(row.lease_epoch >= 1, "a fenced lease was taken");
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn failure_retries_with_backoff_and_does_not_advance() {
    bounded(async {
        let env = setup("internal_retry").await;
        let consumer = Recording::new("probe", EVERYTHING).failing(1);
        let id = ensure_internal_consumer(&env.repo(), consumer.as_ref())
            .await
            .unwrap();
        env.log_events(1, 3, None, false, false).await;
        let running = run(env.worker(Rig::new(WIDE).internal(vec![consumer.clone()])));
        env.wait_failures(id, 1).await;
        let failed = env.cursor(id).await;
        assert_eq!(
            failed.cursor_seq, 0,
            "a failed batch does not move the cursor"
        );
        assert!(consumer.events().is_empty());
        assert!(
            failed.next_micros > 0,
            "the next attempt waits out a backoff"
        );

        env.wait_cursor(id, 3).await;
        running.stop().await;
        assert_eq!(consumer.seqs(), BTreeSet::from([1, 2, 3]));
        assert_eq!(env.cursor(id).await.consecutive_failures, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cannot_be_disabled_by_request_header() {
    bounded(async {
        let env = setup("internal_not_disabled").await;
        let ids = env.tenant().await;
        let consumer = Recording::new("probe", EVERYTHING);
        let id = ensure_internal_consumer(&env.repo(), consumer.as_ref())
            .await
            .unwrap();
        log_usage(
            &env,
            1,
            &ids,
            Some(EventControls {
                disabled: BTreeSet::from([id]),
                ..EventControls::default()
            }),
        )
        .await;
        sqlx::query!("UPDATE event_log_watermark SET high = $1", 1_i64)
            .execute(&env.pool)
            .await
            .unwrap();
        let running = run(env.worker(Rig::new(WIDE).internal(vec![consumer.clone()])));
        env.wait_cursor(id, 1).await;
        running.stop().await;
        assert_eq!(
            consumer.seqs(),
            BTreeSet::from([1]),
            "naming the consumer in x-litellm-disable-integrations does not leave it out"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sees_events_whose_request_asked_no_log_or_named_it_in_the_disable_set() {
    bounded(async {
        let env = setup("internal_no_log").await;
        let ids = env.tenant().await;
        let external = FakeDestination::start().await.unwrap();
        let outside = env
            .add("outside", org_scope(&ids), &external.endpoint())
            .await;
        let consumer = Recording::new("probe", EVERYTHING);
        let id = ensure_internal_consumer(&env.repo(), consumer.as_ref())
            .await
            .unwrap();
        log_usage(
            &env,
            1,
            &ids,
            Some(EventControls {
                disabled: BTreeSet::from([outside, id]),
                ..EventControls::default()
            }),
        )
        .await;
        log_usage(
            &env,
            2,
            &ids,
            Some(EventControls {
                no_log: true,
                ..EventControls::default()
            }),
        )
        .await;
        log_usage(&env, 3, &ids, None).await;
        sqlx::query!("UPDATE event_log_watermark SET high = $1", 3_i64)
            .execute(&env.pool)
            .await
            .unwrap();
        let running = run(env.worker(
            Rig::new(WIDE)
                .loopback_for_every_scope()
                .internal(vec![consumer.clone()]),
        ));
        env.wait_cursor(outside, 3).await;
        env.wait_cursor(id, 3).await;
        running.stop().await;

        let log = env.event_ids().await;
        let delivered: BTreeSet<String> = external.delivered_ids().into_iter().collect();
        let external_seqs: BTreeSet<i64> = log
            .iter()
            .filter(|(_, event)| delivered.contains(*event))
            .map(|(seq, _)| *seq)
            .collect();
        assert_eq!(
            external_seqs,
            BTreeSet::from([3]),
            "the destination honours the disable set and no-log"
        );
        assert_eq!(
            consumer.seqs(),
            BTreeSet::from([1, 2, 3]),
            "the internal consumer sees them all"
        );
        env.close().await;
    })
    .await;
}

struct WithContent(PgEventLog);

fn content_of(event: &IntegrationEvent) -> EventContent {
    EventContent {
        messages: json!([{ "role": "user", "content": format!("question {}", event.seq) }]),
        response: json!({ "text": format!("answer {}", event.seq) }),
        redaction_version: 1,
    }
}

impl EventLogRepo for WithContent {
    fn sequence_batch<'a>(
        &'a self,
        lease: &'a LeaderLease,
        limit: u32,
    ) -> BoxFuture<'a, Result<SequenceOutcome, EventLogError>> {
        self.0.sequence_batch(lease, limit)
    }

    fn read_range<'a>(
        &'a self,
        q: &'a RangeQuery,
    ) -> BoxFuture<'a, Result<Vec<IntegrationEvent>, EventLogError>> {
        Box::pin(async move {
            let mut events = self.0.read_range(q).await?;
            for event in &mut events {
                event.content = Some(content_of(event));
            }
            Ok(events)
        })
    }

    fn watermark(&self) -> BoxFuture<'_, Result<u64, EventLogError>> {
        self.0.watermark()
    }

    fn outbox_depth(&self) -> BoxFuture<'_, Result<u64, EventLogError>> {
        self.0.outbox_depth()
    }
}

async fn content_case(env: &Env, ids: &litellm_test_suite::tenant::FixtureIds) {
    let masking = |input, output| {
        Some(EventControls {
            mask_input: input,
            mask_output: output,
            ..EventControls::default()
        })
    };
    log_usage(env, 1, ids, masking(true, false)).await;
    log_usage(env, 2, ids, masking(false, true)).await;
    log_usage(env, 3, ids, masking(true, true)).await;
    log_usage(env, 4, ids, None).await;
    log_audit(env, 5, ids).await;
    sqlx::query!("UPDATE event_log_watermark SET high = $1", 5_i64)
        .execute(&env.pool)
        .await
        .unwrap();
}

fn text(value: &Value) -> String {
    value.to_string()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sees_only_masked_content_when_the_request_masks_input_or_output() {
    bounded(async {
        let env = setup("internal_masked").await;
        let ids = env.tenant().await;
        let consumer = Recording::new("probe", EVERYTHING);
        let id = ensure_internal_consumer(&env.repo(), consumer.as_ref())
            .await
            .unwrap();
        content_case(&env, &ids).await;
        let running =
            run(env.worker_over(Rig::new(WIDE).internal(vec![consumer.clone()]), WithContent));
        env.wait_cursor(id, 5).await;
        running.stop().await;

        let events = consumer.events();
        let by_seq = |seq: u64| {
            events
                .iter()
                .find(|event| event.seq == seq)
                .and_then(|event| event.content.clone())
        };
        let one = by_seq(1).unwrap();
        assert_eq!(one.messages, json!("[REDACTED]"));
        assert!(text(&one.response).contains("answer 1"));
        let two = by_seq(2).unwrap();
        assert!(text(&two.messages).contains("question 2"));
        assert_eq!(two.response, json!("[REDACTED]"));
        let three = by_seq(3).unwrap();
        assert_eq!(three.messages, json!("[REDACTED]"));
        assert_eq!(three.response, json!("[REDACTED]"));
        let four = by_seq(4).unwrap();
        assert!(text(&four.messages).contains("question 4"));
        assert!(text(&four.response).contains("answer 4"));
        assert!(
            by_seq(5).is_none(),
            "an event no request controls vouch for reaches the consumer without content"
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event.body, EventBody::Other(_)) && event.seq == 5),
            "the event itself is still delivered"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn upsert_by_name_is_idempotent_across_two_instances() {
    bounded(async {
        let env = setup("internal_upsert").await;
        let consumer = Recording::new("probe", &[EventKind::AdminAudit, EventKind::Ops]);
        let one = env.repo();
        let two = env.repo();
        let (a, b) = tokio::join!(
            ensure_internal_consumer(&one, consumer.as_ref()),
            ensure_internal_consumer(&two, consumer.as_ref()),
        );
        let (a, b) = (a.unwrap(), b.unwrap());
        let c = ensure_internal_consumer(&one, consumer.as_ref())
            .await
            .unwrap();
        assert_eq!(a, internal_consumer_id("probe"));
        assert!(a == b && b == c, "every instance names the same row");
        assert_ne!(a, internal_consumer_id("other"));
        assert_eq!(a, internal_consumer_id("probe"), "the id is deterministic");

        let rec = one.by_id(a).await.unwrap().unwrap();
        assert_eq!(rec.kind, IntegrationKind::Internal);
        assert_eq!(rec.config, json!({ "consumer": "probe" }));
        assert_eq!(
            rec.scope,
            litellm_domain::integrations::IntegrationScope::Global
        );
        assert_eq!(rec.event_kinds.len(), 2);
        assert!(rec.event_kinds.contains(&EventKind::AdminAudit));
        assert!(rec.event_kinds.contains(&EventKind::Ops));
        let named: Vec<_> = one
            .list()
            .await
            .unwrap()
            .into_iter()
            .filter(|row| row.id == a)
            .collect();
        assert_eq!(named.len(), 1, "one row, however many instances started it");
        assert_eq!(
            env.cursor(a).await.cursor_seq,
            0,
            "one cursor, started once"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn consumes_filter_limits_the_event_kinds_it_sees() {
    bounded(async {
        let env = setup("internal_consumes").await;
        let ids = env.tenant().await;
        let consumer = Recording::new("audit_only", &[EventKind::AdminAudit]);
        let id = ensure_internal_consumer(&env.repo(), consumer.as_ref())
            .await
            .unwrap();
        log_usage(&env, 1, &ids, None).await;
        log_audit(&env, 2, &ids).await;
        env.log_events(3, 3, Some(&ids), false, false).await;
        log_audit(&env, 4, &ids).await;
        sqlx::query!("UPDATE event_log_watermark SET high = $1", 4_i64)
            .execute(&env.pool)
            .await
            .unwrap();
        let running = run(env.worker(Rig::new(WIDE).internal(vec![consumer.clone()])));
        env.wait_cursor(id, 4).await;
        running.stop().await;
        assert_eq!(
            consumer.seqs(),
            BTreeSet::from([2, 4]),
            "usage and ops events are not read, the cursor still moves past them"
        );
        env.close().await;
    })
    .await;
}

struct BrokenRoutes(PgAlerts);

impl AlertRepo for BrokenRoutes {
    fn routes(&self) -> BoxFuture<'_, Result<Vec<AlertRoute>, RepoError>> {
        Box::pin(async { Err(RepoError::Db("routes are unavailable".to_owned())) })
    }

    fn silences(&self, now: jiff::Timestamp) -> BoxFuture<'_, Result<Vec<Silence>, RepoError>> {
        self.0.silences(now)
    }

    fn touch_state<'a>(
        &'a self,
        alert_type: AlertType,
        dedup_key: &'a str,
        now: jiff::Timestamp,
        window: std::time::Duration,
    ) -> BoxFuture<'a, Result<AlertStateRow, RepoError>> {
        self.0.touch_state(alert_type, dedup_key, now, window)
    }

    fn channel(&self, id: ChannelId) -> BoxFuture<'_, Result<Option<ChannelRow>, RepoError>> {
        self.0.channel(id)
    }

    fn record_delivery<'a>(
        &'a self,
        delivery: &'a AlertDelivery,
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        self.0.record_delivery(delivery)
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn router_cursor_lag_does_not_affect_other_destinations() {
    bounded(async {
        let env = setup("alert_router_lag").await;
        let ids = env.tenant().await;
        let external = FakeDestination::start().await.unwrap();
        let outside = env
            .add("outside", org_scope(&ids), &external.endpoint())
            .await;
        let repo = Arc::new(BrokenRoutes(PgAlerts::new(&env.pools)));
        let clock: Arc<dyn Clock> = Arc::new(SystemClock);
        let sender = Arc::new(ChannelSender::new(
            repo.clone(),
            Vec::new(),
            Arc::new(crate::app::alerting::router::Plain),
            Arc::new(PgOpsAlertWriter::new(&env.pools, clock.clone())),
            clock.clone(),
            RetryPolicy {
                retries: 0,
                wait_scale: 0.0,
            },
        ));
        let router = Arc::new(AlertRouter::new(repo, sender, clock));
        let id = ensure_internal_consumer(&env.repo(), router.as_ref())
            .await
            .unwrap();
        for seq in 1..=3 {
            log_audit(&env, seq, &ids).await;
        }
        sqlx::query!("UPDATE event_log_watermark SET high = $1", 3_i64)
            .execute(&env.pool)
            .await
            .unwrap();
        let running = run(env.worker(
            Rig::new(WIDE)
                .loopback_for_every_scope()
                .internal(vec![router]),
        ));
        env.wait_cursor(outside, 3).await;
        env.wait_failures(id, 1).await;
        running.stop().await;
        assert_eq!(external.delivered_ids().len(), 3);
        assert_eq!(
            env.cursor(id).await.cursor_seq,
            0,
            "the router stays behind and retries, the other destination is not held back"
        );
        env.close().await;
    })
    .await;
}
