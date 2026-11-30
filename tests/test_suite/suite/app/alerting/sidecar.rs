//! The `db_exceptions` sidecar on a real PostgreSQL that goes away and a real Redis (plan Task
//! 68, design §8.22.4): one alert per window across instances, a bounded queue, delivery from
//! the last snapshot while PostgreSQL is unreachable, and the audit write afterwards.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::alerting::{
    AlertPipelineWatchdog, AlertSidecar, DbFailure, ROUTER_NAME, SIDECAR_QUEUE,
    SettlementFailureCounter, SidecarTargets,
};
use litellm_domain::alerting::AlertType;
use litellm_infra_postgres::integrations::PgSidecarLedger;
use litellm_infra_postgres::pools::failure_class;
use litellm_infra_redis::{KeySpace, RedisSidecarClaims};
use litellm_ports::alerting::{
    AlertChannel, ClaimError, DbFailureClass, SidecarAlert, SidecarClaims, SidecarLedger,
};
use litellm_test_suite::redis::TestRedis;
use litellm_util::redaction::SecretRedactor;
use sqlx::Executor;

use super::router::{ManualClock, Plain, World};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

struct RedisDown;

impl SidecarClaims for RedisDown {
    fn claim<'a>(
        &'a self,
        _class: &'a str,
        _window: i64,
        _ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, ClaimError>> {
        Box::pin(async { Err(ClaimError::Unavailable) })
    }
}

fn failure(clock: &ManualClock, operation: &'static str, message: &str) -> DbFailure {
    use litellm_ports::clock::Clock;
    DbFailure {
        operation,
        class: DbFailureClass::Connection,
        message: message.to_owned(),
        at: clock.now(),
    }
}

async fn sidecar_of(
    w: &World,
    instance: &str,
    claims: Arc<dyn SidecarClaims>,
    capacity: usize,
) -> AlertSidecar {
    let targets = Arc::new(SidecarTargets::new());
    let drivers: Vec<Arc<dyn AlertChannel>> = vec![w.channel.clone()];
    targets
        .refresh(&*w.repo, &*w.repo, &Plain, &drivers)
        .await
        .unwrap();
    AlertSidecar::new(
        instance.to_owned(),
        claims,
        targets,
        w.clock.clone(),
        SecretRedactor::new(8).unwrap(),
        capacity,
    )
}

async fn claims(case: &str) -> (Arc<dyn SidecarClaims>, TestRedis) {
    let redis = TestRedis::new(case).unwrap();
    let claims = RedisSidecarClaims::new(connect(&redis).await, KeySpace::new(redis.prefix()));
    (Arc::new(claims), redis)
}

async fn world_with_platform_channel(case: &str) -> (World, litellm_domain::ids::ChannelId) {
    let w = World::open(case).await;
    let channel = w.add_channel(None).await;
    w.add_route("*", ("global", None), channel, None).await;
    (w, channel)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pg_down_still_delivers_one_alert_per_window_across_instances() {
    bounded(async {
        let (w, channel) = world_with_platform_channel("sidecar_two_instances").await;
        let (claims, _redis) = claims("sidecar_two_instances").await;
        let a = sidecar_of(&w, "instance-a", claims.clone(), SIDECAR_QUEUE).await;
        let b = sidecar_of(&w, "instance-b", claims, SIDECAR_QUEUE).await;
        let (closed, _) = w.db().close_to_new_connections().await.unwrap();
        for sidecar in [&a, &b] {
            for _ in 0..3 {
                sidecar.observe(failure(&w.clock, "settle", "connection refused"));
            }
        }
        assert_eq!(
            a.flush().await + b.flush().await,
            0,
            "the window is still open"
        );
        w.clock.advance(120);
        let sent = a.flush().await + b.flush().await;
        assert_eq!(sent, 1, "one instance sends the window");
        let messages = w.channel.to(channel);
        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].alert_type,
            litellm_domain::alerting::AlertType::DbExceptions
        );
        assert_eq!(
            a.flush().await + b.flush().await,
            0,
            "a window is sent once"
        );
        closed.reopen().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sidecar_queue_is_bounded_at_1000() {
    bounded(async {
        let (w, channel) = world_with_platform_channel("sidecar_bounded").await;
        let (claims, _redis) = claims("sidecar_bounded").await;
        let s = sidecar_of(&w, "instance-a", claims, SIDECAR_QUEUE).await;
        for _ in 0..500 {
            s.observe(failure(&w.clock, "old_operation", "down"));
        }
        for _ in 0..SIDECAR_QUEUE {
            s.observe(failure(&w.clock, "new_operation", "down"));
        }
        assert_eq!(s.queued(), SIDECAR_QUEUE);
        assert_eq!(s.dropped(), 500, "the oldest entries made room");
        w.clock.advance(120);
        assert_eq!(s.flush().await, 1);
        let body = &w.channel.to(channel)[0].body;
        assert!(body.contains("new_operation:1000"), "{body}");
        assert!(!body.contains("old_operation"), "{body}");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn redis_down_dedups_per_instance_only() {
    bounded(async {
        let (w, channel) = world_with_platform_channel("sidecar_redis_down").await;
        let a = sidecar_of(&w, "instance-a", Arc::new(RedisDown), SIDECAR_QUEUE).await;
        let b = sidecar_of(&w, "instance-b", Arc::new(RedisDown), SIDECAR_QUEUE).await;
        a.observe(failure(&w.clock, "settle", "down"));
        b.observe(failure(&w.clock, "settle", "down"));
        w.clock.advance(120);
        assert_eq!(a.flush().await, 1);
        assert_eq!(b.flush().await, 1);
        assert_eq!(w.channel.to(channel).len(), 2, "each instance sends once");
        let late = DbFailure {
            at: Timestamp::from_second(w.clock_second() - 120).unwrap(),
            ..failure(&w.clock, "settle", "down")
        };
        a.observe(late);
        assert_eq!(a.flush().await, 0, "the instance does not repeat a window");
        assert_eq!(w.channel.to(channel).len(), 2);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn route_comes_from_the_last_snapshot_when_pg_is_unreachable() {
    bounded(async {
        let (w, channel) = world_with_platform_channel("sidecar_snapshot").await;
        let (claims, _redis) = claims("sidecar_snapshot").await;
        let targets = Arc::new(SidecarTargets::new());
        let drivers: Vec<Arc<dyn AlertChannel>> = vec![w.channel.clone()];
        assert_eq!(
            targets
                .refresh(&*w.repo, &*w.repo, &Plain, &drivers)
                .await
                .unwrap(),
            1
        );
        let s = AlertSidecar::new(
            "instance-a".to_owned(),
            claims,
            targets.clone(),
            w.clock.clone(),
            SecretRedactor::new(8).unwrap(),
            SIDECAR_QUEUE,
        );
        let (closed, _) = w.db().close_to_new_connections().await.unwrap();
        assert!(
            targets
                .refresh(&*w.repo, &*w.repo, &Plain, &drivers)
                .await
                .is_err(),
            "PostgreSQL does not answer"
        );
        s.observe(failure(&w.clock, "settle", "down"));
        w.clock.advance(120);
        assert_eq!(
            s.flush().await,
            1,
            "the snapshot of the last good refresh is used"
        );
        assert_eq!(w.channel.to(channel).len(), 1);
        closed.reopen().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn error_text_is_redacted_and_truncated() {
    bounded(async {
        let (w, channel) = world_with_platform_channel("sidecar_redaction").await;
        let (claims, _redis) = claims("sidecar_redaction").await;
        let s = sidecar_of(&w, "instance-a", claims, SIDECAR_QUEUE).await;
        let secret = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789";
        let long = format!(
            "password authentication failed {secret} {}",
            "x".repeat(5000)
        );
        s.observe(failure(&w.clock, "settle", &long));
        w.clock.advance(120);
        assert_eq!(s.flush().await, 1);
        let body = &w.channel.to(channel)[0].body;
        assert!(!body.contains(secret), "{body}");
        assert!(body.contains("REDACTED"), "{body}");
        assert!(
            body.len() < 2400,
            "the message is cut at 2000 characters: {}",
            body.len()
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn recovery_backfills_through_the_outbox_marked_sidecar_and_event_log_has_one_writer() {
    bounded(async {
        let (w, _channel) = world_with_platform_channel("sidecar_backfill").await;
        let (claims, _redis) = claims("sidecar_backfill").await;
        let s = sidecar_of(&w, "instance-a", claims, SIDECAR_QUEUE).await;
        let (closed, _) = w.db().close_to_new_connections().await.unwrap();
        s.observe(failure(&w.clock, "settle", "down"));
        w.clock.advance(120);
        assert_eq!(s.flush().await, 1);
        let ledger = PgSidecarLedger::new(&w.pools);
        assert_eq!(s.backfill(&ledger).await, 0, "PostgreSQL is still down");
        assert_eq!(s.unrecorded(), 1, "the alert waits for the next try");
        closed.reopen().await.unwrap();
        assert_eq!(s.backfill(&ledger).await, 1);
        assert_eq!(s.unrecorded(), 0);

        let rows = sqlx::query!(
            r#"SELECT kind AS "kind!", metadata AS "metadata!" FROM event_outbox
                WHERE metadata->'detail'->>'sidecar' = 'true'"#
        )
        .fetch_all(&w.pool)
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].kind, "ops");
        assert_eq!(rows[0].metadata["alert_type"], "db_exceptions");
        assert_eq!(rows[0].metadata["detail"]["instance"], "instance-a");

        let alert = SidecarAlert {
            instance: "instance-a".to_owned(),
            class: DbFailureClass::Connection,
            window: 1,
            operations: Default::default(),
            message: "again".to_owned(),
            sent_at: Timestamp::now(),
        };
        ledger.record(&alert).await.unwrap();
        ledger.record(&alert).await.unwrap();
        let again = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE metadata->>'summary' = 'again'"#
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert_eq!(again, 1, "recording the same alert twice writes it once");
        let log = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_log"#)
            .fetch_one(&w.pool)
            .await
            .unwrap();
        assert_eq!(
            log, 0,
            "the sidecar never writes event_log, the sequencer does"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn transaction_errors_are_classified_by_what_they_say_about_the_database() {
    bounded(async {
        let w = World::open("sidecar_classes").await;
        let raise = |code: &str| {
            format!("DO $$ BEGIN RAISE EXCEPTION 'x' USING ERRCODE = '{code}'; END $$")
        };
        for (code, class) in [
            ("40001", Some(DbFailureClass::Serialization)),
            ("40P01", Some(DbFailureClass::Serialization)),
            ("57014", Some(DbFailureClass::Timeout)),
            ("55P03", Some(DbFailureClass::Timeout)),
            ("57P01", Some(DbFailureClass::Connection)),
            ("08006", Some(DbFailureClass::Connection)),
            ("23505", None),
            ("22012", None),
        ] {
            let error = w.pool.execute(raise(code).as_str()).await.unwrap_err();
            assert_eq!(failure_class(&error), class, "{code}");
        }
        let (closed, _) = w.db().close_to_new_connections().await.unwrap();
        let refused = <sqlx::postgres::PgConnection as sqlx::Connection>::connect(&w.db().url())
            .await
            .unwrap_err();
        assert_eq!(failure_class(&refused), Some(DbFailureClass::Connection));
        closed.reopen().await.unwrap();
        assert_eq!(
            failure_class(&sqlx::Error::PoolTimedOut),
            Some(DbFailureClass::Timeout)
        );
        assert_eq!(failure_class(&sqlx::Error::RowNotFound), None);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn three_consecutive_settlement_failures_emit_failed_tracking_spend_once_per_hour() {
    bounded(async {
        let (w, channel) = world_with_platform_channel("sidecar_settle_counter").await;
        let (claims, _redis) = claims("sidecar_settle_counter").await;
        let sidecar = Arc::new(sidecar_of(&w, "instance-a", claims, SIDECAR_QUEUE).await);
        let counter = SettlementFailureCounter::new(sidecar, w.clock.clone());
        assert!(!counter.failed().await);
        assert!(!counter.failed().await);
        assert!(
            w.channel.to(channel).is_empty(),
            "two failures are not an alert"
        );
        assert!(
            counter.failed().await,
            "the third consecutive failure raises it"
        );
        assert!(!counter.failed().await, "once an hour");
        w.clock.advance(3599);
        assert!(!counter.failed().await);
        w.clock.advance(2);
        assert!(counter.failed().await, "an hour later it may raise again");
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 2);
        assert!(
            sent.iter()
                .all(|m| m.alert_type == AlertType::FailedTrackingSpend)
        );

        counter.succeeded();
        w.clock.advance(7200);
        assert!(!counter.failed().await && !counter.failed().await);
        assert!(counter.failed().await, "a success starts the count again");
        w.close().await;
    })
    .await;
}

async fn router_cursor(w: &World, cursor: i64) {
    let id = ulid::Ulid::new();
    sqlx::query!(
        "INSERT INTO integrations (id, scope, kind, name, config, created_by)
         VALUES ($1, 'global', 'internal', 'alert_router', '{\"consumer\": \"alert_router\"}', 'test')",
        litellm_infra_postgres::ids::to_uuid(id)
    )
    .execute(&w.pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO integration_cursors (integration_id, cursor_seq) VALUES ($1, $2)",
        litellm_infra_postgres::ids::to_uuid(id),
        cursor
    )
    .execute(&w.pool)
    .await
    .unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stalled_alert_router_is_reported_through_the_sidecar() {
    bounded(async {
        let (w, channel) = world_with_platform_channel("sidecar_watchdog").await;
        let (claims, _redis) = claims("sidecar_watchdog").await;
        let sidecar = Arc::new(sidecar_of(&w, "instance-a", claims, SIDECAR_QUEUE).await);
        let watchdog =
            AlertPipelineWatchdog::new(w.repo.clone(), sidecar, w.clock.clone(), ROUTER_NAME);
        router_cursor(&w, 0).await;
        watchdog.check().await.unwrap();
        assert!(w.channel.to(channel).is_empty(), "nothing is waiting");

        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, metadata, sequenced_at)
             VALUES (1, current_date, gen_random_uuid(), 'alert', '{}',
                     timestamptz 'epoch' + $1::bigint * interval '1 microsecond')",
            w.clock_micros()
        )
        .execute(&w.pool)
        .await
        .unwrap();
        w.clock.advance(299);
        watchdog.check().await.unwrap();
        assert!(
            w.channel.to(channel).is_empty(),
            "under five minutes is not a stall"
        );
        w.clock.advance(60);
        watchdog.check().await.unwrap();
        watchdog.check().await.unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 1, "one report however often it looks");
        assert!(sent[0].title.contains("stalled"));

        sqlx::query!("UPDATE integration_cursors SET cursor_seq = 1")
            .execute(&w.pool)
            .await
            .unwrap();
        watchdog.check().await.unwrap();
        watchdog.check().await.unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 2, "one recovery notice");
        assert!(sent[1].title.contains("recovered"));

        let (closed, _) = w.db().close_to_new_connections().await.unwrap();
        assert!(
            watchdog.check().await.is_err(),
            "no answer from PostgreSQL leaves the verdict"
        );
        assert_eq!(w.channel.to(channel).len(), 2);
        closed.reopen().await.unwrap();
        w.close().await;
    })
    .await;
}
