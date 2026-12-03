//! The daily event log retention job on the real event log, cursors, dedup and payload tables
//! (design §8.19.3, §8.19.8): partitions are dropped only when every destination is past them or
//! stalled with the skipped range on record, the drop obeys the partition naming rule, expired
//! dedup entries and sealed payloads are deleted by their own expiry and nothing else.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use jiff::civil::{Date, date};
use jiff::tz::TimeZone;
use jiff::{SignedDuration, Timestamp, ToSpan};
use litellm_app::UlidGen;
use litellm_app::integrations::{EventLogRetention, MAX_PURGE_BATCHES, PURGE_BATCH};
use litellm_app::jobs::{DEFAULT_AHEAD_MONTHS, Job, partitions_ahead};
use litellm_domain::ids::{InstanceId, IntegrationId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_postgres::event_log::PgEventLogRetention;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_infra_postgres::partitions::PgPartitionMaintenance;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{CursorError, CursorRepo, GapReason, GapRepo};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::partitions::PartitionedTable;
use litellm_test_suite::fake_destination::FakeDestination;
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use super::delivery::{Env, Rig, WIDE, setup, start};
use crate::support::bounded;

const JOB: JobName = JobName("event_log_retention");
pub(crate) const SEVEN_DAYS: Duration = Duration::from_secs(7 * 86_400);

pub(crate) struct Clk(AtomicI64);

impl Clk {
    pub(crate) fn at(t: Timestamp) -> Arc<Clk> {
        Arc::new(Clk(AtomicI64::new(t.as_microsecond())))
    }

    pub(crate) fn set(&self, t: Timestamp) {
        self.0.store(t.as_microsecond(), Ordering::SeqCst);
    }
}

impl Clock for Clk {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

pub(crate) fn ts(text: &str) -> Timestamp {
    text.parse().unwrap()
}

#[derive(Clone, Copy)]
pub(crate) enum Window {
    Feb2026,
    YearEnd,
    Leap2028,
}

impl Window {
    pub(crate) fn days(self) -> Vec<Date> {
        let (from, to) = match self {
            Window::Feb2026 => (date(2026, 2, 20), date(2026, 3, 10)),
            Window::YearEnd => (date(2026, 12, 20), date(2027, 1, 10)),
            Window::Leap2028 => (date(2028, 2, 20), date(2028, 3, 10)),
        };
        let mut days = Vec::new();
        let mut day = from;
        while day <= to {
            days.push(day);
            day += 1.day();
        }
        days
    }
}

/// Creates the `event_log` partitions of every day of `window`.
pub(crate) async fn attach(pool: &PgPool, window: Window) {
    match window {
        Window::Feb2026 => {
            sqlx::query!(
                r#"DO $$ DECLARE d date; BEGIN
                   FOR d IN SELECT g::date FROM generate_series(date '2026-02-20', date '2026-03-10', interval '1 day') g LOOP
                     EXECUTE format('CREATE TABLE event_log_p%s PARTITION OF event_log FOR VALUES FROM (%L) TO (%L)',
                                    to_char(d, 'YYYYMMDD'), d, d + 1);
                   END LOOP; END $$"#
            )
            .execute(pool)
            .await
            .unwrap();
        }
        Window::YearEnd => {
            sqlx::query!(
                r#"DO $$ DECLARE d date; BEGIN
                   FOR d IN SELECT g::date FROM generate_series(date '2026-12-20', date '2027-01-10', interval '1 day') g LOOP
                     EXECUTE format('CREATE TABLE event_log_p%s PARTITION OF event_log FOR VALUES FROM (%L) TO (%L)',
                                    to_char(d, 'YYYYMMDD'), d, d + 1);
                   END LOOP; END $$"#
            )
            .execute(pool)
            .await
            .unwrap();
        }
        Window::Leap2028 => {
            sqlx::query!(
                r#"DO $$ DECLARE d date; BEGIN
                   FOR d IN SELECT g::date FROM generate_series(date '2028-02-20', date '2028-03-10', interval '1 day') g LOOP
                     EXECUTE format('CREATE TABLE event_log_p%s PARTITION OF event_log FOR VALUES FROM (%L) TO (%L)',
                                    to_char(d, 'YYYYMMDD'), d, d + 1);
                   END LOOP; END $$"#
            )
            .execute(pool)
            .await
            .unwrap();
        }
    }
}

pub(crate) fn log_partition(day: Date) -> String {
    format!("event_log_p{}", day.strftime("%Y%m%d"))
}

/// Writes `per_day` events into each day's partition, numbering the seqs from 1 in day order,
/// and moves the watermark to the last one. Returns the last seq of each day.
pub(crate) async fn seed_days(pool: &PgPool, days: &[Date], per_day: i64) -> Vec<i64> {
    let mut last = Vec::new();
    for (index, day) in days.iter().enumerate() {
        let from = i64::try_from(index).unwrap() * per_day + 1;
        let to = from + per_day - 1;
        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, metadata)
             SELECT s, $3::text::date, gen_random_uuid(), 'ops', '{}'::jsonb
               FROM generate_series($1::bigint, $2::bigint) s",
            from,
            to,
            day.to_string()
        )
        .execute(pool)
        .await
        .unwrap();
        last.push(to);
    }
    let high = last.last().copied().unwrap_or(0);
    sqlx::query!("UPDATE event_log_watermark SET high = $1", high)
        .execute(pool)
        .await
        .unwrap();
    last
}

pub(crate) async fn log_partitions(pool: &PgPool) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT c.relname::text AS "name!"
             FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
            WHERE inh.inhparent = 'event_log'::regclass AND c.relname <> 'event_log_default'
            ORDER BY 1"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

pub(crate) async fn elect(pool: &PgPool, epoch: i64) -> LeaderLease {
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
         ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        JOB.0,
        epoch
    )
    .execute(pool)
    .await
    .unwrap();
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

pub(crate) fn job(
    pools: &PgPools,
    clock: Arc<Clk>,
    retention: Duration,
) -> EventLogRetention<PgEventLogRetention> {
    EventLogRetention::new(
        PgEventLogRetention::new(pools, Duration::from_millis(500)),
        Arc::new(PgOpsAlertWriter::new(pools, clock.clone())),
        clock,
        retention,
    )
}

pub(crate) async fn set_cursor(pool: &PgPool, id: IntegrationId, seq: i64, state: &str) {
    sqlx::query!(
        "UPDATE integration_cursors SET cursor_seq = $2, state = $3 WHERE integration_id = $1",
        to_uuid(id.ulid()),
        seq,
        state
    )
    .execute(pool)
    .await
    .unwrap();
}

pub(crate) async fn stalled_alerts(pool: &PgPool) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT metadata->>'summary' AS "summary!" FROM event_outbox
            WHERE kind = 'ops' AND metadata->>'alert_type' = 'integration_stalled'
            ORDER BY 1"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

pub(crate) fn mentions(alerts: &[String], id: IntegrationId) -> bool {
    alerts
        .iter()
        .any(|summary| summary.contains(&id.to_string()))
}

pub(crate) async fn add(env: &Env, name: &str) -> IntegrationId {
    env.add(name, IntegrationScope::Global, "http://127.0.0.1:9/ingest")
        .await
}

/// The February 2026 window with ten events a day: seqs 1..=190, the first six days (to seq 60)
/// ended at least seven days before 2026-03-05 12:00 UTC.
pub(crate) async fn seeded_february(env: &Env) -> Vec<i64> {
    attach(&env.pool, Window::Feb2026).await;
    seed_days(&env.pool, &Window::Feb2026.days(), 10).await
}

pub(crate) const MARCH_5_NOON: &str = "2026-03-05T12:00:00Z";
pub(crate) const DROPPED_HIGH: i64 = 60;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn partition_dropped_only_after_all_cursors_pass() {
    bounded(async {
        let env = setup("retention_after_cursors").await;
        seeded_february(&env).await;
        let behind = add(&env, "behind").await;
        let head = add(&env, "head").await;
        set_cursor(&env.pool, behind, 0, "active").await;
        set_cursor(&env.pool, head, 190, "active").await;
        let clock = Clk::at(ts("2026-02-27T00:00:00Z"));
        let lease = elect(&env.pool, 1).await;
        let retention = job(&env.pools, clock.clone(), SEVEN_DAYS);
        let all = log_partitions(&env.pool).await;

        retention.run_once(&lease).await.unwrap();
        assert_eq!(
            log_partitions(&env.pool).await,
            all,
            "nothing is older than the retention yet, so nothing goes"
        );
        let row = env.cursor(behind).await;
        assert_eq!((row.state.as_str(), row.cursor_seq), ("active", 0));
        assert!(stalled_alerts(&env.pool).await.is_empty());

        clock.set(ts(MARCH_5_NOON));
        retention.run_once(&lease).await.unwrap();
        let kept: Vec<String> = Window::Feb2026
            .days()
            .into_iter()
            .filter(|day| *day >= date(2026, 2, 26))
            .map(log_partition)
            .collect();
        assert_eq!(log_partitions(&env.pool).await, kept);
        assert_eq!(env.cursor(behind).await.state, "stalled");
        let head_row = env.cursor(head).await;
        assert_eq!(
            (head_row.state.as_str(), head_row.cursor_seq),
            ("active", 190)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lagging_destination_is_stalled_and_gap_recorded() {
    bounded(async {
        let env = setup("retention_stalled_gap").await;
        seeded_february(&env).await;
        let table = [
            ("head", 190, "active", 190, "active", None),
            ("mid", 75, "active", 75, "active", None),
            ("edge", DROPPED_HIGH, "active", DROPPED_HIGH, "active", None),
            (
                "by_one",
                59,
                "active",
                DROPPED_HIGH,
                "stalled",
                Some((60, GapReason::Retention)),
            ),
            (
                "far",
                0,
                "active",
                DROPPED_HIGH,
                "stalled",
                Some((1, GapReason::Retention)),
            ),
            (
                "misconfigured",
                10,
                "misconfigured",
                DROPPED_HIGH,
                "misconfigured",
                Some((11, GapReason::Retention)),
            ),
            (
                "deferred",
                20,
                "deferred_unlicensed",
                DROPPED_HIGH,
                "deferred_unlicensed",
                Some((21, GapReason::DeferredEvicted)),
            ),
            (
                "already_stalled",
                5,
                "stalled",
                DROPPED_HIGH,
                "stalled",
                Some((6, GapReason::Retention)),
            ),
        ];
        let mut ids = Vec::new();
        for (name, cursor, state, ..) in table {
            let id = add(&env, name).await;
            set_cursor(&env.pool, id, cursor, state).await;
            ids.push(id);
        }
        let epochs_before: Vec<i64> = {
            let mut epochs = Vec::new();
            for id in &ids {
                epochs.push(env.cursor(*id).await.lease_epoch);
            }
            epochs
        };
        let clock = Clk::at(ts(MARCH_5_NOON));
        let lease = elect(&env.pool, 1).await;
        let retention = job(&env.pools, clock.clone(), SEVEN_DAYS);

        retention.run_once(&lease).await.unwrap();

        for (index, (name, cursor, _, want_cursor, want_state, want_gap)) in
            table.iter().enumerate()
        {
            let id = ids[index];
            let row = env.cursor(id).await;
            assert_eq!(
                (row.cursor_seq, row.state.as_str()),
                (*want_cursor, *want_state),
                "{name}"
            );
            let gaps = GapRepo::list(&env.repo(), id).await.unwrap();
            match want_gap {
                Some((from, reason)) => {
                    assert_eq!(gaps.len(), 1, "{name}");
                    assert_eq!(
                        (gaps[0].from_seq, gaps[0].to_seq, gaps[0].reason),
                        (u64::try_from(*from).unwrap(), 60, *reason),
                        "{name}"
                    );
                    assert_eq!(
                        gaps[0].from_seq,
                        u64::try_from(*cursor).unwrap() + 1,
                        "{name}: the gap starts right after the old cursor"
                    );
                    assert_eq!(row.lease_epoch, epochs_before[index] + 1, "{name}");
                }
                None => {
                    assert!(gaps.is_empty(), "{name}");
                    assert_eq!(row.lease_epoch, epochs_before[index], "{name}");
                }
            }
        }

        let alerts = stalled_alerts(&env.pool).await;
        let alerted: Vec<&str> = table
            .iter()
            .enumerate()
            .filter(|(index, _)| mentions(&alerts, ids[*index]))
            .map(|(_, row)| row.0)
            .collect();
        assert_eq!(alerted, ["by_one", "far", "already_stalled"]);

        let before = alerts.len();
        retention.run_once(&lease).await.unwrap();
        assert_eq!(
            stalled_alerts(&env.pool).await.len(),
            before,
            "a second run in the same hour neither repeats the alert nor the gap"
        );
        for id in &ids {
            assert!(GapRepo::list(&env.repo(), *id).await.unwrap().len() <= 1);
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stalled_destination_is_fenced_out_and_never_claimed() {
    bounded(async {
        let env = setup("retention_stalled_fence").await;
        seeded_february(&env).await;
        let id = add(&env, "holder").await;
        set_cursor(&env.pool, id, 0, "active").await;
        let repo = env.repo();
        let clock = Clk::at(ts(MARCH_5_NOON));
        let due = Timestamp::now() + SignedDuration::from_secs(5);
        let held = repo
            .claim(InstanceId::new(Ulid::new()), 8, due)
            .await
            .unwrap();
        let claimed = held.into_iter().find(|c| c.integration_id == id).unwrap();

        job(&env.pools, clock.clone(), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        assert_eq!(
            repo.advance(&claimed, 190, claimed.breaker).await,
            Err(CursorError::LeaseLost),
            "the holder from before the drop cannot move the cursor"
        );
        let later = repo
            .claim(
                InstanceId::new(Ulid::new()),
                8,
                due + SignedDuration::from_hours(1),
            )
            .await
            .unwrap();
        assert!(
            later.iter().all(|c| c.integration_id != id),
            "a stalled destination is not leased"
        );
        assert_eq!(env.cursor(id).await.cursor_seq, DROPPED_HIGH);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stalled_destination_resumes_and_never_reads_dropped_partitions() {
    bounded(async {
        let env = setup("retention_resume").await;
        seeded_february(&env).await;
        let fake = FakeDestination::start().await.unwrap();
        let id = env
            .add("lagging", IntegrationScope::Global, &fake.endpoint())
            .await;
        set_cursor(&env.pool, id, 0, "active").await;
        let clock = Clk::at(ts(MARCH_5_NOON));
        job(&env.pools, clock.clone(), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();
        assert_eq!(env.cursor(id).await.state, "stalled");
        let retained = env.event_ids().await;
        assert_eq!(retained.len(), 130, "days from 2026-02-26 on remain");

        env.repo()
            .resume(id, litellm_app::SystemClock.now())
            .await
            .unwrap();
        let running = start(env.worker(Rig::new(WIDE)));
        env.wait_cursor(id, 190).await;
        running.stop().await;

        let mut delivered = fake.accepted_ids();
        delivered.sort();
        let mut expected: Vec<String> = retained.into_values().collect();
        expected.sort();
        assert_eq!(delivered, expected, "only retained events, each once");
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cursor_at_head_blocks_no_drop() {
    bounded(async {
        let env = setup("retention_head").await;
        seeded_february(&env).await;
        let a = add(&env, "a").await;
        let b = add(&env, "b").await;
        set_cursor(&env.pool, a, 190, "active").await;
        set_cursor(&env.pool, b, DROPPED_HIGH, "active").await;
        let clock = Clk::at(ts(MARCH_5_NOON));
        job(&env.pools, clock, SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        let expected: Vec<String> = Window::Feb2026
            .days()
            .into_iter()
            .filter(|day| *day >= date(2026, 2, 26))
            .map(log_partition)
            .collect();
        assert_eq!(log_partitions(&env.pool).await, expected);
        for id in [a, b] {
            assert!(GapRepo::list(&env.repo(), id).await.unwrap().is_empty());
            assert_eq!(env.cursor(id).await.state, "active");
        }
        assert!(stalled_alerts(&env.pool).await.is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deferred_cursor_never_triggers_integration_stalled() {
    bounded(async {
        let env = setup("retention_deferred_alert").await;
        seeded_february(&env).await;
        let id = add(&env, "deferred").await;
        set_cursor(&env.pool, id, 3, "deferred_unlicensed").await;
        job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        assert_eq!(env.cursor(id).await.state, "deferred_unlicensed");
        assert!(stalled_alerts(&env.pool).await.is_empty());
        let stalled = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM integration_cursors WHERE state = 'stalled'"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(stalled, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deferred_cursor_does_not_block_partition_drop_and_gap_reason_is_deferred_evicted() {
    bounded(async {
        let env = setup("retention_deferred_drop").await;
        seeded_february(&env).await;
        let id = add(&env, "deferred").await;
        set_cursor(&env.pool, id, 3, "deferred_unlicensed").await;
        job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        let remaining = log_partitions(&env.pool).await;
        assert_eq!(
            remaining.first().map(String::as_str),
            Some("event_log_p20260226")
        );
        let gaps = GapRepo::list(&env.repo(), id).await.unwrap();
        assert_eq!(gaps.len(), 1);
        assert_eq!(
            (gaps[0].from_seq, gaps[0].to_seq, gaps[0].reason),
            (4, 60, GapReason::DeferredEvicted)
        );
        env.close().await;
    })
    .await;
}

struct ZoneCase {
    now: &'static str,
    retention: Duration,
}

const ZONE_CASES: [ZoneCase; 9] = [
    ZoneCase {
        now: "2026-03-04T23:59:59.999999Z",
        retention: SEVEN_DAYS,
    },
    ZoneCase {
        now: "2026-03-05T00:00:00Z",
        retention: SEVEN_DAYS,
    },
    ZoneCase {
        now: "2026-03-05T00:00:00.000001Z",
        retention: SEVEN_DAYS,
    },
    ZoneCase {
        now: "2026-03-05T12:00:00Z",
        retention: Duration::from_secs(36 * 3600),
    },
    ZoneCase {
        now: "2027-01-02T23:59:59Z",
        retention: SEVEN_DAYS,
    },
    ZoneCase {
        now: "2027-01-03T00:00:00Z",
        retention: SEVEN_DAYS,
    },
    ZoneCase {
        now: "2027-01-09T00:00:00Z",
        retention: SEVEN_DAYS,
    },
    ZoneCase {
        now: "2028-03-07T00:00:00Z",
        retention: SEVEN_DAYS,
    },
    ZoneCase {
        now: "2028-03-08T00:00:00Z",
        retention: SEVEN_DAYS,
    },
];

/// The partitions of every window that still end after `cutoff`, by the rule "a partition goes
/// when its upper bound, UTC midnight of the next day, is at or before the cutoff".
fn expected_after(cutoff: Timestamp) -> Vec<String> {
    let mut names: Vec<String> = [Window::Feb2026, Window::YearEnd, Window::Leap2028]
        .into_iter()
        .flat_map(Window::days)
        .filter(|day| {
            let upper = (*day + 1.day())
                .to_zoned(TimeZone::UTC)
                .unwrap()
                .timestamp();
            upper > cutoff
        })
        .map(log_partition)
        .collect();
    names.sort();
    names
}

async fn utc_pools(env: &Env) -> PgPools {
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(env._db.url()),
        read_replica_url: None,
        sizes: PoolSizes {
            auth: 1,
            admission: 2,
            admin: 2,
            jobs: 4,
            analytics: 2,
            logging: 1,
        },
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-retention-zone".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let shown = sqlx::query_scalar!(r#"SELECT current_setting('TimeZone') AS "zone!""#)
        .fetch_one(pools.jobs())
        .await
        .unwrap();
    assert_eq!(
        shown, "UTC",
        "the pools pin the session zone, so the cutoff must not depend on it"
    );
    pools
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn retention_boundary_is_exact_across_months_years_and_leap_days() {
    bounded(async {
        {
            let zone = "UTC";
            let env = setup("retention_boundary").await;
            let pools = utc_pools(&env).await;
            let mut days = Vec::new();
            for window in [Window::Feb2026, Window::YearEnd, Window::Leap2028] {
                attach(&env.pool, window).await;
                days.extend(window.days());
            }
            let per_day = 2;
            seed_days(&env.pool, &days, per_day).await;
            let clock = Clk::at(ts(CASES_START));
            let lease = elect(&env.pool, 1).await;
            for case in &ZONE_CASES {
                let now = ts(case.now);
                clock.set(now);
                let retention = job(&pools, clock.clone(), case.retention);
                retention.run_once(&lease).await.unwrap();
                let cutoff = now - SignedDuration::try_from(case.retention).unwrap();
                let expected = expected_after(cutoff);
                assert_eq!(
                    log_partitions(&env.pool).await,
                    expected,
                    "{zone} at {} with {:?}",
                    case.now,
                    case.retention
                );
                assert_eq!(
                    rows_in(&env.pool, &expected).await,
                    i64::try_from(expected.len()).unwrap() * per_day,
                    "{zone} at {}: every retained partition keeps all its rows",
                    case.now
                );
            }
            pools.close().await.unwrap();
            env.close().await;
        }
    })
    .await;
}

const CASES_START: &str = "2026-01-01T00:00:00Z";

async fn rows_in(pool: &PgPool, names: &[String]) -> i64 {
    let mut rows = 0_i64;
    for name in names {
        rows += sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_log WHERE tableoid = to_regclass($1)"#,
            name
        )
        .fetch_one(pool)
        .await
        .unwrap();
    }
    rows
}

async fn attach_strays(pool: &PgPool) {
    sqlx::query!(
        r#"CREATE TABLE "event_log_p20260101_backup" PARTITION OF event_log
             FOR VALUES FROM ('2026-01-01') TO ('2026-01-02')"#
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        r#"CREATE TABLE "event_log_pabcdefgh" PARTITION OF event_log
             FOR VALUES FROM ('2026-01-02') TO ('2026-01-03')"#
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        r#"CREATE TABLE "event_log_p2026010" PARTITION OF event_log
             FOR VALUES FROM ('2026-01-03') TO ('2026-01-04')"#
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        r#"CREATE TABLE "EVENT_LOG_P20260104" PARTITION OF event_log
             FOR VALUES FROM ('2026-01-04') TO ('2026-01-05')"#
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        r#"CREATE TABLE "event_log_p20260105; DROP TABLE users; --" PARTITION OF event_log
             FOR VALUES FROM ('2026-01-05') TO ('2026-01-06')"#
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        r#"CREATE TABLE "event_log_x_p20260106" PARTITION OF event_log
             FOR VALUES FROM ('2026-01-06') TO ('2026-01-07')"#
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO event_log (seq, event_day, event_id, kind, metadata)
         SELECT 900 + s, date '2026-01-01' + s, gen_random_uuid(), 'ops', '{}'::jsonb
           FROM generate_series(0, 5) s"
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn all_partition_names(pool: &PgPool) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT c.relname::text AS "name!"
             FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
            WHERE inh.inhparent = 'event_log'::regclass ORDER BY 1"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

async fn stray_rows(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_log WHERE seq >= 900"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn partition_names_outside_the_rule_are_never_dropped() {
    bounded(async {
        let env = setup("retention_stray_names").await;
        seeded_february(&env).await;
        attach_strays(&env.pool).await;
        let before = all_partition_names(&env.pool).await;
        assert_eq!(stray_rows(&env.pool).await, 6);

        let outcome = job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await;
        outcome.unwrap();

        let after = all_partition_names(&env.pool).await;
        let strays: Vec<&String> = before
            .iter()
            .filter(|name| {
                !Window::Feb2026
                    .days()
                    .into_iter()
                    .any(|d| **name == log_partition(d))
            })
            .filter(|name| name.as_str() != "event_log_default")
            .collect();
        assert_eq!(strays.len(), 6);
        for name in strays {
            assert!(after.contains(name), "{name} must survive");
        }
        assert_eq!(stray_rows(&env.pool).await, 6, "no stray row is lost");
        assert!(
            !after.contains(&"event_log_p20260225".to_owned()),
            "the partitions that follow the rule still expire"
        );
        let users = sqlx::query_scalar!(r#"SELECT to_regclass('users') IS NOT NULL AS "exists!""#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert!(users, "a partition name is never run as SQL");
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_partition_name_the_drop_would_act_on_but_the_rule_rejects_stops_everything() {
    bounded(async {
        let env = setup("retention_refused_name").await;
        seeded_february(&env).await;
        sqlx::query!(
            "CREATE TABLE event_log_p202601 PARTITION OF event_log
               FOR VALUES FROM ('2026-01-01') TO ('2026-02-01')"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, metadata)
             VALUES (901, date '2026-01-15', gen_random_uuid(), 'ops', '{}'::jsonb)"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let lagging = add(&env, "lagging").await;
        set_cursor(&env.pool, lagging, 0, "active").await;
        sqlx::query!(
            "INSERT INTO event_dedup (dedup_key, first_seq, expires_at)
             VALUES ('old', 1, timestamptz '2026-01-01 00:00:00+00')"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let before = all_partition_names(&env.pool).await;
        let retention = job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS);
        let lease = elect(&env.pool, 1).await;

        let error = retention.run_once(&lease).await.unwrap_err();

        assert_eq!(
            error,
            JobError::Job("event_log_retention_failed: partition_name".to_owned()),
            "the error names the stage, never a partition"
        );
        assert_eq!(all_partition_names(&env.pool).await, before, "no DDL ran");
        assert_eq!(stray_rows(&env.pool).await, 1);
        let row = env.cursor(lagging).await;
        assert_eq!((row.state.as_str(), row.cursor_seq), ("active", 0));
        assert!(
            GapRepo::list(&env.repo(), lagging)
                .await
                .unwrap()
                .is_empty()
        );
        let dedup = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_dedup"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(dedup, 0, "the cleanups after the failed step still ran");

        sqlx::query!("DROP TABLE event_log_p202601")
            .execute(&env.pool)
            .await
            .unwrap();
        retention.run_once(&lease).await.unwrap();
        assert_eq!(env.cursor(lagging).await.state, "stalled");
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn retention_failure_text_carries_no_sql_or_connection_details() {
    bounded(async {
        let env = setup("retention_error_text").await;
        seeded_february(&env).await;
        let lagging = add(&env, "lagging").await;
        set_cursor(&env.pool, lagging, 0, "active").await;
        sqlx::query!(
            "CREATE FUNCTION p8_leaky_error() RETURNS trigger LANGUAGE plpgsql AS
             $$ BEGIN RAISE EXCEPTION 'postgres://svc:hunter2@db.internal:5432/ledger SELECT secret FROM vault'; END $$"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER p8_leaky_error BEFORE INSERT ON integration_gaps
               FOR EACH ROW EXECUTE FUNCTION p8_leaky_error()"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let retention = job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS);

        let error = retention
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap_err();

        let text = error.to_string();
        assert_eq!(text, "event_log_retention_failed: stall_lagging");
        for leaked in ["hunter2", "postgres://", "SELECT", "vault", "integration_gaps"] {
            assert!(!text.contains(leaked), "{leaked} leaked into {text}");
        }
        let ops = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE metadata::text LIKE '%hunter2%'"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(ops, 0);
        assert_eq!(env.cursor(lagging).await.state, "active", "rolled back");
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deposed_leader_changes_nothing() {
    bounded(async {
        let env = setup("retention_fenced").await;
        seeded_february(&env).await;
        let lagging = add(&env, "lagging").await;
        set_cursor(&env.pool, lagging, 0, "active").await;
        sqlx::query!(
            "INSERT INTO event_dedup (dedup_key, first_seq, expires_at)
             VALUES ('old', 1, timestamptz '2026-01-01 00:00:00+00')"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let stale = elect(&env.pool, 1).await;
        elect(&env.pool, 2).await;
        let before = log_partitions(&env.pool).await;

        let error = job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS)
            .run_once(&stale)
            .await
            .unwrap_err();

        assert!(matches!(error, JobError::Fenced { .. }), "{error}");
        assert_eq!(log_partitions(&env.pool).await, before);
        assert_eq!(env.cursor(lagging).await.state, "active");
        let dedup = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_dedup"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(dedup, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn expired_dedup_rows_are_deleted_by_the_retention_job() {
    bounded(async {
        let env = setup("retention_dedup").await;
        let now = ts("2026-03-05T12:00:00Z");
        for (key, at) in [
            ("expired_long_ago", "2026-01-01T00:00:00Z"),
            ("expired_a_microsecond_ago", "2026-03-05T11:59:59.999999Z"),
            ("expires_exactly_now", "2026-03-05T12:00:00Z"),
            ("expires_in_a_microsecond", "2026-03-05T12:00:00.000001Z"),
            ("live", "2026-04-01T00:00:00Z"),
        ] {
            sqlx::query!(
                "INSERT INTO event_dedup (dedup_key, first_seq, expires_at)
                 VALUES ($1, 1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond')",
                key,
                ts(at).as_microsecond()
            )
            .execute(&env.pool)
            .await
            .unwrap();
        }
        let retention = job(&env.pools, Clk::at(now), SEVEN_DAYS);
        retention
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        let left: Vec<String> =
            sqlx::query_scalar!(r#"SELECT dedup_key AS "k!" FROM event_dedup ORDER BY 1"#)
                .fetch_all(&env.pool)
                .await
                .unwrap();
        assert_eq!(
            left,
            ["expires_exactly_now", "expires_in_a_microsecond", "live"]
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn purges_work_off_a_backlog_in_batches() {
    bounded(async {
        let env = setup("retention_backlog").await;
        let rows = i64::from(PURGE_BATCH) * 2 + 7;
        assert!(rows < i64::from(PURGE_BATCH * MAX_PURGE_BATCHES));
        sqlx::query!(
            "INSERT INTO event_dedup (dedup_key, first_seq, expires_at)
             SELECT 'k' || s, s, timestamptz '2026-01-01 00:00:00+00' FROM generate_series(1, $1::bigint) s",
            rows
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO event_payloads (payload_ref, event_day, team_id, sealed, redaction_version, expires_at)
             SELECT gen_random_uuid(), date '2026-01-01', gen_random_uuid(), '\\x00'::bytea, 0,
                    timestamptz '2026-01-02 00:00:00+00'
               FROM generate_series(1, $1::bigint) s",
            rows
        )
        .execute(&env.pool)
        .await
        .unwrap();

        job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        let dedup = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_dedup"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        let payloads = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_payloads"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!((dedup, payloads), (0, 0));
        env.close().await;
    })
    .await;
}

struct Payload {
    team: Uuid,
    payload_ref: Uuid,
    sealed: Vec<u8>,
}

async fn put_payload(
    pool: &PgPool,
    team: Uuid,
    day: &str,
    sealed: &[u8],
    expires_at: Timestamp,
) -> Payload {
    let payload_ref = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO event_payloads (payload_ref, event_day, team_id, sealed, redaction_version, expires_at)
         VALUES ($1, $2::text::date, $3, $4, 1, timestamptz 'epoch' + $5::bigint * interval '1 microsecond')",
        payload_ref,
        day,
        team,
        sealed,
        expires_at.as_microsecond()
    )
    .execute(pool)
    .await
    .unwrap();
    Payload {
        team,
        payload_ref,
        sealed: sealed.to_vec(),
    }
}

async fn payload_refs(pool: &PgPool) -> Vec<Uuid> {
    let mut refs = sqlx::query_scalar!(r#"SELECT payload_ref AS "r!" FROM event_payloads"#)
        .fetch_all(pool)
        .await
        .unwrap();
    refs.sort();
    refs
}

fn sorted(mut refs: Vec<Uuid>) -> Vec<Uuid> {
    refs.sort();
    refs
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn payloads_expire_on_schedule() {
    bounded(async {
        let env = setup("retention_payloads").await;
        let now = ts("2026-03-05T12:00:00Z");
        let team = to_uuid(Ulid::new());
        let gone_long = put_payload(
            &env.pool,
            team,
            "2026-02-01",
            b"a",
            ts("2026-02-08T00:00:00Z"),
        )
        .await;
        let gone_us = put_payload(
            &env.pool,
            team,
            "2026-03-05",
            b"b",
            ts("2026-03-05T11:59:59.999999Z"),
        )
        .await;
        let at_now = put_payload(&env.pool, team, "2026-03-05", b"c", now).await;
        let later = put_payload(
            &env.pool,
            team,
            "2026-03-05",
            b"d",
            ts("2026-03-05T12:00:00.000001Z"),
        )
        .await;
        let clock = Clk::at(now);
        let retention = job(&env.pools, clock.clone(), SEVEN_DAYS);
        let lease = elect(&env.pool, 1).await;

        retention.run_once(&lease).await.unwrap();
        assert_eq!(
            payload_refs(&env.pool).await,
            sorted(vec![at_now.payload_ref, later.payload_ref]),
            "{:?} and {:?} expired",
            gone_long.payload_ref,
            gone_us.payload_ref
        );

        clock.set(ts("2026-03-05T12:00:00.000002Z"));
        retention.run_once(&lease).await.unwrap();
        assert!(payload_refs(&env.pool).await.is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn payload_deletion_is_isolated_between_teams() {
    bounded(async {
        let env = setup("retention_payload_teams").await;
        sqlx::query!(
            "CREATE TABLE event_payloads_p20260301 PARTITION OF event_payloads
               FOR VALUES FROM ('2026-03-01') TO ('2026-03-02')"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let now = ts("2026-03-05T12:00:00Z");
        let team_a = to_uuid(Ulid::new());
        let team_b = to_uuid(Ulid::new());
        let expired = ts("2026-03-05T00:00:00Z");
        let alive = ts("2026-04-05T00:00:00Z");

        let mut doomed = Vec::new();
        let mut kept = Vec::new();
        for day in ["2026-03-01", "2026-03-05"] {
            doomed.push(put_payload(&env.pool, team_a, day, b"team a expired", expired).await);
            kept.push(put_payload(&env.pool, team_b, day, b"team b alive", alive).await);
        }
        kept.push(put_payload(&env.pool, team_a, "2026-03-05", b"team a alive", alive).await);
        doomed.push(
            put_payload(
                &env.pool,
                team_b,
                "2026-03-01",
                b"team b short policy",
                expired,
            )
            .await,
        );

        job(&env.pools, Clk::at(now), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        let left = payload_refs(&env.pool).await;
        assert_eq!(
            left,
            sorted(kept.iter().map(|p| p.payload_ref).collect()),
            "only rows past their own expiry went, whatever their team or day"
        );
        for payload in &kept {
            let sealed = sqlx::query_scalar!(
                r#"SELECT sealed AS "s!" FROM event_payloads WHERE payload_ref = $1"#,
                payload.payload_ref
            )
            .fetch_one(&env.pool)
            .await
            .unwrap();
            assert_eq!(
                sealed, payload.sealed,
                "team {} kept its bytes",
                payload.team
            );
        }
        for payload in &doomed {
            assert!(!left.contains(&payload.payload_ref));
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn payload_outlives_the_event_log_partition_of_its_day() {
    bounded(async {
        let env = setup("retention_payload_outlives").await;
        seeded_february(&env).await;
        let team = to_uuid(Ulid::new());
        let long_policy = put_payload(
            &env.pool,
            team,
            "2026-02-20",
            b"ninety days",
            ts("2026-05-21T00:00:00Z"),
        )
        .await;

        job(&env.pools, Clk::at(ts(MARCH_5_NOON)), SEVEN_DAYS)
            .run_once(&elect(&env.pool, 1).await)
            .await
            .unwrap();

        assert!(
            !log_partitions(&env.pool)
                .await
                .contains(&log_partition(date(2026, 2, 20)))
        );
        assert_eq!(payload_refs(&env.pool).await, vec![long_policy.payload_ref]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn partition_lead_is_set_per_granularity() {
    bounded(async {
        let env = setup("retention_partition_lead").await;
        let maintenance =
            PgPartitionMaintenance::new(&env.pools, Duration::from_millis(500), Arc::new(UlidGen));
        let today = Timestamp::now().to_zoned(TimeZone::UTC).date();

        for t in PartitionedTable::ALL {
            let ahead = partitions_ahead(t, DEFAULT_AHEAD_MONTHS);
            maintenance.ensure_unfenced(t, ahead).await.unwrap();
        }

        let day_tables = [PartitionedTable::EventLog, PartitionedTable::EventPayloads];
        for t in day_tables {
            let names = sqlx::query_scalar!(
                r#"SELECT c.relname::text AS "name!"
                     FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
                    WHERE inh.inhparent = $1::text::regclass AND c.relname ~ '_p[0-9]{8}$'
                    ORDER BY 1"#,
                t.name()
            )
            .fetch_all(&env.pool)
            .await
            .unwrap();
            let expected: Vec<String> = (0..=7)
                .map(|i| format!("{}_p{}", t.name(), (today + i.days()).strftime("%Y%m%d")))
                .collect();
            assert_eq!(
                names,
                expected,
                "{} gets a week of days at start-up",
                t.name()
            );
        }
        let months = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
                WHERE inh.inhparent = 'spend_events'::regclass AND c.relname ~ '_p[0-9]{6}$'"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(months, i64::from(DEFAULT_AHEAD_MONTHS) + 1);
        env.close().await;
    })
    .await;
}
