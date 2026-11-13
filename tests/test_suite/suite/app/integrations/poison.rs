//! Poison event isolation, dead letters and replay on the real event log and dead letter queue,
//! against locally controllable destinations (plan D11; design §8.19.3 "毒事件"): a refused
//! batch is halved until the bad events are known, they park as dead letters, everything else is
//! delivered once, and a parked event can be replayed from its stored copy.

use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_app::integrations::ReplayError;
use litellm_domain::ids::{EventId, InstanceId, IntegrationId};
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationScope,
};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{CursorRepo, DlqEntry, DlqRepo};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination};
use serde_json::json;
use ulid::Ulid;

use super::delivery::{ManualClock, Recorder, Rig, ScaledClock, WIDE, setup, start};
use super::retention::{Clk, Window, attach, elect, job, log_partitions, seed_days, ts};
use crate::support::bounded;

fn reject(ids: Vec<String>, delay: Duration) -> Behavior {
    Behavior::RejectBatchHolding { ids, delay }
}

fn parked_event(seq: u64) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: EventId::new(Ulid::new()),
        kind: EventKind::Ops,
        org: None,
        team: None,
        key: None,
        body: EventBody::Other(json!({ "n": seq })),
        content: None,
    }
}

fn entry(event: IntegrationEvent, had_content: bool) -> DlqEntry {
    DlqEntry {
        event,
        reason: "rejected by the destination".to_owned(),
        attempts: 1,
        parked_at: ts("2026-03-05T12:00:00Z"),
        had_content,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn single_bad_event_in_a_batch_of_512_lands_in_dlq_in_nine_probes() {
    bounded(async {
        for bad in [1_i64, 300, 512] {
            let env = setup("poison_512").await;
            let fake = FakeDestination::start().await.unwrap();
            let id = env
                .add("dest", IntegrationScope::Global, &fake.endpoint())
                .await;
            env.log_events(1, 512, None, false, false).await;
            let ids = env.event_ids().await;
            fake.set(reject(vec![ids[&bad].clone()], Duration::ZERO));
            let metrics = Arc::new(Recorder::default());
            let running = start(env.worker(Rig::new(WIDE).metrics(metrics.clone())));
            env.wait_cursor(id, 512).await;
            running.stop().await;

            let probes = fake.received().len() - 1;
            assert!(
                probes <= 10,
                "bad seq {bad}: {probes} probes after the refused batch, at most ceil(log2 512) + 1"
            );
            let mut accepted = fake.accepted_ids();
            accepted.sort();
            let mut expected: Vec<String> = ids
                .iter()
                .filter(|(seq, _)| **seq != bad)
                .map(|(_, id)| id.clone())
                .collect();
            expected.sort();
            assert_eq!(
                accepted, expected,
                "bad seq {bad}: 511 delivered, each once"
            );
            let parked = DlqRepo::list(&env.repo(), id, 10).await.unwrap();
            assert_eq!(parked.len(), 1);
            assert_eq!(i64::try_from(parked[0].event.seq).unwrap(), bad);
            assert_eq!(parked[0].event.event_id.to_string(), ids[&bad]);
            assert_eq!(metrics.dlq.load(std::sync::atomic::Ordering::SeqCst), 1);
            env.close().await;
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn permanent_event_index_skips_bisection() {
    bounded(async {
        let env = setup("poison_index").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 64, None, false, false).await;
        let ids = env.event_ids().await;
        fake.set(Behavior::RejectEvent(ids[&17].clone()));
        let running = start(env.worker(Rig::new(WIDE)));
        env.wait_cursor(id, 64).await;
        running.stop().await;

        assert_eq!(
            fake.received().len(),
            2,
            "the refused batch and one resend without the named event"
        );
        assert_eq!(fake.accepted_ids().len(), 63);
        let parked = DlqRepo::list(&env.repo(), id, 10).await.unwrap();
        assert_eq!(parked.len(), 1);
        assert_eq!(parked[0].event.seq, 17);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn two_bad_events_both_isolated() {
    bounded(async {
        let env = setup("poison_two").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 256, None, false, false).await;
        let ids = env.event_ids().await;
        fake.set(reject(
            vec![ids[&10].clone(), ids[&200].clone()],
            Duration::ZERO,
        ));
        let running = start(env.worker(Rig::new(WIDE)));
        env.wait_cursor(id, 256).await;
        running.stop().await;

        let parked: Vec<u64> = DlqRepo::list(&env.repo(), id, 10)
            .await
            .unwrap()
            .iter()
            .map(|entry| entry.event.seq)
            .collect();
        assert_eq!(parked, [10, 200]);
        let mut accepted = fake.accepted_ids();
        accepted.sort();
        let mut expected: Vec<String> = ids
            .iter()
            .filter(|(seq, _)| **seq != 10 && **seq != 200)
            .map(|(_, id)| id.clone())
            .collect();
        expected.sort();
        assert_eq!(
            accepted, expected,
            "254 events, each delivered exactly once"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn retryable_during_bisection_stops_without_dlq() {
    bounded(async {
        let env = setup("poison_retryable").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 16, None, false, false).await;
        let ids = env.event_ids().await;
        fake.set(Behavior::Script(vec![
            reject(vec![ids[&12].clone()], Duration::ZERO),
            Behavior::Ok,
            Behavior::Status(503),
        ]));
        let clock = ManualClock::new();
        let running = start(env.worker(Rig::new(WIDE).clock(clock.clone())));
        env.wait_failures(id, 1).await;
        running.stop().await;

        let row = env.cursor(id).await;
        assert_eq!(
            row.cursor_seq, 8,
            "the cursor stands behind the first unresolved event, after what was delivered"
        );
        assert_eq!(row.consecutive_failures, 1);
        assert!(row.last_error.is_some());
        assert!(DlqRepo::list(&env.repo(), id, 10).await.unwrap().is_empty());
        let expected: Vec<String> = (1..=8).map(|seq| ids[&seq].clone()).collect();
        assert_eq!(fake.accepted_ids(), expected);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn dlq_replay_redelivers_and_discard_drops() {
    bounded(async {
        let env = setup("poison_replay").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        let repo = env.repo();
        let worker = env.worker(Rig::new(WIDE));
        let plain = parked_event(7);
        let with_content = parked_event(8);
        let to_discard = parked_event(9);
        repo.push(id, &entry(plain.clone(), false)).await.unwrap();
        repo.push(id, &entry(with_content.clone(), true))
            .await
            .unwrap();
        repo.push(id, &entry(to_discard.clone(), false))
            .await
            .unwrap();

        fake.set(Behavior::Status(503));
        assert_eq!(
            worker.replay(id, 7).await,
            Err(ReplayError::Delivery(DeliveryError::Retryable {
                retry_after: None
            }))
        );
        fake.set(Behavior::Status(401));
        assert_eq!(
            worker.replay(id, 7).await,
            Err(ReplayError::Delivery(DeliveryError::PermanentBatch {
                reason: "destination_unauthorized"
            }))
        );
        assert_eq!(
            DlqRepo::list(&repo, id, 10).await.unwrap().len(),
            3,
            "a failed replay leaves the dead letter parked"
        );

        fake.set(Behavior::Ok);
        let outcome = worker.replay(id, 7).await.unwrap();
        assert!(!outcome.content_expired);
        let outcome = worker.replay(id, 8).await.unwrap();
        assert!(outcome.content_expired, "the copy cannot carry the content");
        assert_eq!(
            fake.accepted_ids(),
            [
                plain.event_id.to_string(),
                with_content.event_id.to_string()
            ]
        );
        let left = DlqRepo::list(&repo, id, 10).await.unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].event.seq, 9);

        repo.discard(id, 9).await.unwrap();
        assert!(DlqRepo::list(&repo, id, 10).await.unwrap().is_empty());
        assert_eq!(
            worker.replay(id, 9).await,
            Err(ReplayError::NotFound),
            "a discarded dead letter is gone"
        );
        assert_eq!(
            worker.replay(IntegrationId::new(Ulid::new()), 7).await,
            Err(ReplayError::NotFound)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn dlq_replay_after_event_log_retention_uses_the_stored_copy() {
    bounded(async {
        let env = setup("poison_replay_retention").await;
        attach(&env.pool, Window::Feb2026).await;
        seed_days(&env.pool, &Window::Feb2026.days(), 10).await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        sqlx::query!(
            "UPDATE integration_cursors SET cursor_seq = 0 WHERE integration_id = $1",
            litellm_infra_postgres::ids::to_uuid(id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let ids = env.event_ids().await;
        fake.set(Behavior::RejectEvent(ids[&5].clone()));
        let worker = env.worker(Rig::new(WIDE));
        let running = start(Arc::clone(&worker));
        env.wait_cursor(id, 190).await;
        running.stop().await;
        assert_eq!(DlqRepo::list(&env.repo(), id, 10).await.unwrap().len(), 1);

        let clock = Clk::at(ts("2026-03-05T12:00:00Z"));
        let lease = elect(&env.pool, 1).await;
        litellm_app::jobs::Job::run_once(
            &job(&env.pools, clock, Duration::from_secs(7 * 86_400)),
            &lease,
        )
        .await
        .unwrap();
        assert!(
            !log_partitions(&env.pool)
                .await
                .contains(&"event_log_p20260220".to_owned())
        );
        assert!(
            !env.event_ids().await.contains_key(&5),
            "the event log row of the parked event is gone"
        );

        fake.set(Behavior::Ok);
        let before = fake.accepted_ids().len();
        let outcome = worker.replay(id, 5).await.unwrap();

        assert!(!outcome.content_expired);
        let accepted = fake.accepted_ids();
        assert_eq!(accepted.len(), before + 1);
        assert_eq!(
            accepted.last(),
            Some(&ids[&5]),
            "same event id as the original"
        );
        assert!(DlqRepo::list(&env.repo(), id, 10).await.unwrap().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bisection_renews_the_lease_and_respects_the_round_budget() {
    bounded(async {
        let env = setup("poison_lease").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 8, None, false, false).await;
        let ids = env.event_ids().await;
        fake.set(reject(vec![ids[&5].clone()], Duration::from_millis(1500)));
        // Model time runs 10 times faster, so the five sends of about 1.5 s each outlast the
        // 60 s lease unless it is renewed every 2 s.
        let clock = ScaledClock::new(10);
        let running = start(
            env.worker(
                Rig::new(WIDE)
                    .clock(clock.clone())
                    .renew_every(Duration::from_secs(2)),
            ),
        );
        while fake.received().is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let rival = env.repo();
        let until = Instant::now() + Duration::from_secs(6);
        while Instant::now() < until {
            let taken = rival
                .claim(InstanceId::new(Ulid::new()), 8, clock.now())
                .await
                .unwrap();
            assert!(
                taken.is_empty(),
                "a second holder took the destination during the bisection"
            );
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        env.wait_cursor(id, 8).await;
        running.stop().await;
        let parked = DlqRepo::list(&env.repo(), id, 10).await.unwrap();
        assert_eq!(parked.len(), 1);
        assert_eq!(parked[0].event.seq, 5);
        env.close().await;

        let env = setup("poison_budget").await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("dest", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 64, None, false, false).await;
        let ids = env.event_ids().await;
        fake.set(reject(vec![ids[&1].clone()], Duration::from_millis(500)));
        let clock = ManualClock::new();
        let running = start(
            env.worker(
                Rig::new(WIDE)
                    .clock(clock.clone())
                    .round_budget(Duration::from_millis(1200)),
            ),
        );
        env.wait_failures(id, 1).await;
        tokio::time::sleep(Duration::from_secs(2)).await;
        running.stop().await;

        let sent = fake.received().len();
        assert!(sent <= 4, "the search stopped at the budget, {sent} sends");
        let row = env.cursor(id).await;
        assert_eq!(row.cursor_seq, 0);
        assert_eq!(row.consecutive_failures, 1);
        assert!(!row.leased, "the lease is released at the end of the round");
        assert!(DlqRepo::list(&env.repo(), id, 10).await.unwrap().is_empty());
        env.close().await;
    })
    .await;
}
