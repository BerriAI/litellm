//! P2 background jobs (plan Task 16 Step 4b, R3; D28).

use std::time::Duration;

use litellm_app::jobs::{IdempotencyCleanup, Job, Schedule};
use litellm_domain::ids::InstanceId;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::jobs::{JobError, JobLock};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn idempotency_records_expire() {
    bounded(async {
        let db = TestDb::fresh("jobs_p2_idempotency_expire").unwrap();
        let pool = db.pool().await.unwrap();
        let cfg = PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-jobs-p2".to_owned(),
            close_timeout: Duration::from_secs(30),
        };
        let pools = PgPools::connect(&cfg).await.unwrap();
        sqlx::query!(
            "INSERT INTO idempotency_keys (principal_id, key, request_sha256, completed,
                                           resource_id, expires_at)
             SELECT 'user:01J0000000000000000000000', k, repeat('a', 64), true, 'x', at
               FROM (VALUES ('expired', now() - interval '1 second'),
                            ('live', now() + interval '1 hour')) AS v(k, at)"
        )
        .execute(&pool)
        .await
        .unwrap();
        let job = IdempotencyCleanup {
            repo: PgIdempotencyRepo::new(&pools),
        };
        assert_eq!(job.name().0, "idempotency_cleanup");
        assert_eq!(job.schedule(), Schedule::Every(Duration::from_secs(3600)));
        assert!(job.admin_only());

        let lock = PgJobLock::connect(
            &SecretValue::new(db.url()),
            InstanceId::new(Ulid::new()),
            &pools,
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let stale = lock.try_acquire(job.name()).await.unwrap().unwrap();
        lock.release(&stale).await.unwrap();
        let lease = lock.try_acquire(job.name()).await.unwrap().unwrap();
        let fenced = job.run_once(&stale).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        let keys = |pool: sqlx::PgPool| async move {
            sqlx::query_scalar!("SELECT key FROM idempotency_keys ORDER BY key")
                .fetch_all(&pool)
                .await
                .unwrap()
        };
        assert_eq!(keys(pool.clone()).await, ["expired", "live"]);

        job.run_once(&lease).await.unwrap();
        assert_eq!(keys(pool.clone()).await, ["live"]);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        pools.close().await.unwrap();
    })
    .await;
}

// ---- Partition maintenance and billing archive (plan Task 12; §8.16, §8.7.1, D23, R3) ----

use jiff::civil::Date;
use jiff::tz::TimeZone;
use jiff::{Timestamp, ToSpan};
use litellm_app::SystemClock;
use litellm_app::jobs::{
    BillingArchive, DEFAULT_AHEAD_MONTHS, DEFAULT_ARCHIVE_AGE, DEFAULT_ARCHIVE_BATCH,
    DEFAULT_MONTH_MARGIN, DEFAULT_RETENTION_MONTHS, PartitionMaintenance,
};
use litellm_domain::billing::{BillingOpState, SettlementBasis};
use litellm_domain::ids::{OperationId, UserId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::{to_uuid, ts_to_micros};
use litellm_infra_postgres::partitions::PgPartitionMaintenance;
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, BillingError, BillingRepo, SettleOutcome, SettlementBatch,
};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobName, LeaderLease};
use litellm_ports::partitions::{PartitionMaintenanceRepo, PartitionedTable};
use litellm_test_suite::billing::backdate_admitted_operation;
use litellm_test_suite::spans::SpanCapture;
use tracing_subscriber::fmt::format::FmtSpan;

use crate::infra_postgres::billing::{
    Ledger, counted, llm_detail, money, monthly, settlement, statement_counts,
};
use crate::support::LogBuf;

const DAY: Duration = Duration::from_secs(86_400);

/// The fixed past month the cases attach a partition for (static DDL, any year works).
const PAST_MONTH: &str = "spend_events_p202001";

fn this_month() -> Date {
    Timestamp::now()
        .to_zoned(TimeZone::UTC)
        .date()
        .first_of_month()
}

fn utc(d: Date) -> Timestamp {
    d.to_zoned(TimeZone::UTC).unwrap().timestamp()
}

fn ts(text: &str) -> Timestamp {
    text.parse().unwrap()
}

/// The current month and the three after it, plus the DEFAULT partition, sorted.
fn months_ahead(t: PartitionedTable) -> Vec<String> {
    let month = this_month();
    let mut names: Vec<String> = (0..4)
        .map(|i| format!("{}_p{}", t.name(), (month + i.months()).strftime("%Y%m")))
        .collect();
    names.push(format!("{}_default", t.name()));
    names.sort();
    names
}

/// Partitions attached to `t`, sorted.
async fn attached(l: &Ledger, t: PartitionedTable) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT c.relname::text AS "name!"
             FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
            WHERE inh.inhparent = $1::text::regclass
            ORDER BY 1"#,
        t.name()
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
}

/// Attaches the `spend_events` partition of January 2020.
async fn attach_past_month(l: &Ledger) {
    sqlx::query!(
        "CREATE TABLE spend_events_p202001 PARTITION OF spend_events
           FOR VALUES FROM ('2020-01-01 00:00:00+00') TO ('2020-02-01 00:00:00+00')"
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

/// Attaches the `spend_events` partition of February 2020.
async fn attach_past_month_2(l: &Ledger) {
    sqlx::query!(
        "CREATE TABLE spend_events_p202002 PARTITION OF spend_events
           FOR VALUES FROM ('2020-02-01 00:00:00+00') TO ('2020-03-01 00:00:00+00')"
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

/// One leader lease of `job` and one stale lease (an earlier epoch) of the same job.
async fn leases(l: &Ledger, job: &'static str) -> (PgJobLock, LeaderLease, LeaderLease) {
    let lock = PgJobLock::connect(
        &SecretValue::new(l.db.url()),
        InstanceId::new(Ulid::new()),
        &l.pools,
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    let stale = lock.try_acquire(JobName(job)).await.unwrap().unwrap();
    lock.release(&stale).await.unwrap();
    let lease = lock.try_acquire(JobName(job)).await.unwrap().unwrap();
    (lock, lease, stale)
}

fn maintenance(
    l: &Ledger,
    retention_months: u32,
) -> PartitionMaintenance<PgPartitionMaintenance, SystemClock> {
    maintenance_at(l, retention_months, SystemClock)
}

/// A clock standing still at one instant (the job reads `now` only through its `Clock`).
#[derive(Debug, Clone, Copy)]
struct FixedClock(Timestamp);

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        self.0
    }
}

fn maintenance_at<C: Clock>(
    l: &Ledger,
    retention_months: u32,
    clock: C,
) -> PartitionMaintenance<PgPartitionMaintenance, C> {
    PartitionMaintenance {
        repo: PgPartitionMaintenance::new(&l.pools),
        clock,
        ahead_months: DEFAULT_AHEAD_MONTHS,
        retention_months,
        max_bytes: None,
        month_margin: DEFAULT_MONTH_MARGIN,
    }
}

fn archive(
    l: &Ledger,
    older_than: Duration,
) -> BillingArchive<litellm_infra_postgres::billing::PgBillingRepo> {
    BillingArchive {
        repo: l.repo.clone(),
        older_than,
        batch: 100,
    }
}

/// A new one-operation batch on a team budget of 10.00.
fn batch(l: &Ledger, bound: &str) -> AdmissionBatch {
    l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], bound)
}

/// Admits `b` (moved to `at` when given), dispatches it and settles `amount` authoritatively.
async fn settled_op(
    l: &Ledger,
    b: AdmissionBatch,
    at: Option<Timestamp>,
    amount: &str,
) -> OperationId {
    let op = l.repo.admit(b).await.unwrap().ops[0].id;
    if let Some(at) = at {
        backdate_admitted_operation(&l.pool, op, at).await.unwrap();
    }
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    let settled = l
        .repo
        .settle(SettlementBatch {
            lease: Some(lease),
            items: vec![settlement(
                l,
                op,
                money(amount),
                SettlementBasis::Authoritative,
            )],
        })
        .await
        .unwrap();
    assert_eq!(
        settled.items[0].outcome,
        SettleOutcome::Applied {
            state: BillingOpState::Settled,
            amount: money(amount)
        }
    );
    op
}

/// An operation admitted at `at`, dispatched and settled `Unknown`: uncertain.
async fn uncertain_at(l: &Ledger, at: Timestamp) -> OperationId {
    let deployment = l.deployment().await;
    let mut b = batch(l, "0.20");
    b.ops[0].deployment = Some(deployment);
    let op = l.repo.admit(b).await.unwrap().ops[0].id;
    backdate_admitted_operation(&l.pool, op, at).await.unwrap();
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    let mut item = settlement(l, op, Money::ZERO, SettlementBasis::Unknown);
    item.usage_detail = llm_detail(l, deployment, Usage::default());
    let settled = l
        .repo
        .settle(SettlementBatch {
            lease: Some(lease),
            items: vec![item],
        })
        .await
        .unwrap();
    assert_eq!(
        settled.items[0].outcome,
        SettleOutcome::Applied {
            state: BillingOpState::Uncertain,
            amount: Money::ZERO
        }
    );
    op
}

/// Resolves an uncertain operation as never executed (cancelled).
async fn resolve_not_executed(l: &Ledger, op: OperationId) {
    let lease = l
        .repo
        .take_over(op, InstanceId::new(Ulid::new()))
        .await
        .unwrap();
    l.repo
        .resolve_not_executed(
            op,
            lease,
            serde_json::json!({"upstream": "no request recorded"}),
            UserId::new(Ulid::new()),
        )
        .await
        .unwrap();
}

async fn operation_ids(l: &Ledger) -> Vec<sqlx::types::Uuid> {
    sqlx::query_scalar!("SELECT id FROM billing_operations ORDER BY id")
        .fetch_all(&l.pool)
        .await
        .unwrap()
}

/// A spend event row at `at` written directly (no operation), for partition placement cases.
async fn raw_spend_event(l: &Ledger, at: Timestamp) {
    let catalog = to_uuid(l.price.catalog.ulid());
    sqlx::query!(
        "INSERT INTO spend_events
           (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot, role,
            origin, org_id, team_id, resource_kind, resource_id, charge_policy, status,
            catalog_version_id, overrides_revision, cost, price_missing, detail, cost_breakdown)
         VALUES (timestamptz 'epoch' + $1::bigint * interval '1 microsecond', gen_random_uuid(),
                 gen_random_uuid(), gen_random_uuid(), 0, 0, 0, 'primary', 'user', $2, $3,
                 'model_group', gen_random_uuid(), 'billable', 'settled', $4, 0, 0.10, false,
                 '{}'::jsonb, '{}'::jsonb)",
        ts_to_micros(at),
        to_uuid(l.tenant.org),
        to_uuid(l.tenant.team),
        catalog
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

async fn default_rows(l: &Ledger) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events_default"#)
        .fetch_one(&l.pool)
        .await
        .unwrap()
}

/// `count` operations settled in January 2020 whose spend-event partition the maintenance job
/// has since dropped (13-month retention), plus the current partitions of both tables. They
/// ended now; [`end_at`] moves an end into the past.
async fn expired_detail_ops(
    l: &Ledger,
    lease: &LeaderLease,
    count: usize,
) -> Vec<(AdmissionBatch, OperationId)> {
    attach_past_month(l).await;
    let mut ops = Vec::new();
    for _ in 0..count {
        let b = batch(l, "0.30");
        let op = settled_op(l, b.clone(), Some(ts("2020-01-15T00:00:00Z")), "0.30").await;
        ops.push((b, op));
    }
    maintenance(l, DEFAULT_RETENTION_MONTHS)
        .run_once(lease)
        .await
        .unwrap();
    assert!(
        !attached(l, PartitionedTable::SpendEvents)
            .await
            .contains(&PAST_MONTH.to_owned())
    );
    ops
}

/// Moves a final operation's `terminal_at` to `at` (PostgreSQL time cannot be set in a test).
async fn end_at(l: &Ledger, op: OperationId, at: Timestamp) {
    let moved = sqlx::query!(
        "UPDATE billing_operations
            SET terminal_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
          WHERE id = $1 AND terminal_at IS NOT NULL",
        to_uuid(op.ulid()),
        ts_to_micros(at)
    )
    .execute(&l.pool)
    .await
    .unwrap()
    .rows_affected();
    assert_eq!(moved, 1);
}

/// One expired-detail operation that also ended in January 2020: eligible for the archive.
async fn archivable_op(l: &Ledger, lease: &LeaderLease) -> (AdmissionBatch, OperationId) {
    let (b, op) = expired_detail_ops(l, lease, 1).await.remove(0);
    end_at(l, op, ts("2020-01-16T00:00:00Z")).await;
    (b, op)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn partitions_are_created_three_months_ahead() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("jobs_p2_partitions_ahead", 2).await;
        let (lock, lease, _) = leases(&l, "partition_maintenance").await;
        let job = maintenance(&l, DEFAULT_RETENTION_MONTHS);
        assert_eq!(job.name().0, "partition_maintenance");
        assert_eq!(job.schedule(), Schedule::Every(DAY));
        assert!(job.admin_only());

        job.run_once(&lease).await.unwrap();
        for t in [
            PartitionedTable::SpendEvents,
            PartitionedTable::BillingArchive,
        ] {
            assert_eq!(attached(&l, t).await, months_ahead(t));
        }
        // BEGIN + fence + lock_timeout + the partition function, per write transaction.
        assert_eq!(
            statement_counts(&cap, "partitions.ensure_txn"),
            vec![counted(4, 0), counted(4, 0)]
        );
        assert_eq!(
            statement_counts(&cap, "partitions.drop_txn"),
            vec![counted(4, 0)]
        );
        for span in cap.closed("partitions.ensure_txn") {
            assert!(span.contains_key("db.lock_held_us"), "{span:?}");
        }

        // A second run creates nothing more.
        job.run_once(&lease).await.unwrap();
        assert_eq!(
            attached(&l, PartitionedTable::SpendEvents).await,
            months_ahead(PartitionedTable::SpendEvents)
        );
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn default_partition_rows_are_reported() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .with_span_events(FmtSpan::NONE)
            .finish();
        let _guard = litellm_test_suite::spans::set_thread_default(subscriber);
        let l = Ledger::open("jobs_p2_default_rows", 2).await;
        let (lock, lease, _) = leases(&l, "partition_maintenance").await;
        let job = maintenance(&l, DEFAULT_RETENTION_MONTHS);
        job.run_once(&lease).await.unwrap();

        // The current month's partition disappears; a write of this month lands in DEFAULT.
        let dropped = sqlx::query_scalar!(
            r#"SELECT litellm_drop_partitions_before('spend_events'::regclass,
                 (date_trunc('month', now() AT TIME ZONE 'UTC') + interval '1 month')
                   AT TIME ZONE 'UTC') AS "n!""#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(dropped, 1);
        raw_spend_event(&l, Timestamp::now()).await;
        assert_eq!(default_rows(&l).await, 1);

        // The alert comes first; the month's partition then cannot be created over DEFAULT
        // rows, and that failure is reported as is.
        let failed = job.run_once(&lease).await;
        assert!(matches!(failed, Err(JobError::Db(_))), "{failed:?}");
        let text = logs.text();
        let line = text
            .lines()
            .find(|line| line.contains("partition_default_has_rows"))
            .unwrap_or_else(|| panic!("no alert in {text}"));
        assert!(line.contains("ERROR"), "{line}");
        assert!(line.contains("spend_events"), "{line}");
        let ops =
            sqlx::query!(r#"SELECT metadata, dedup_key FROM event_outbox WHERE kind = 'ops'"#)
                .fetch_all(&l.pool)
                .await
                .unwrap();
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].metadata["alert"], "partition_default_has_rows");
        assert_eq!(ops[0].metadata["table"], "spend_events");
        assert_eq!(ops[0].metadata["rows"], 1);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cleanup_skips_partitions_with_open_operations() {
    bounded(async {
        let l = Ledger::open("jobs_p2_cleanup_open_ops", 2).await;
        let (lock, lease, _) = leases(&l, "partition_maintenance").await;
        attach_past_month(&l).await;
        let open = uncertain_at(&l, ts("2020-01-15T00:00:00Z")).await;

        // Retention 0: every completed month is due, but the open operation's month is kept.
        let job = maintenance(&l, 0);
        job.run_once(&lease).await.unwrap();
        let parts = attached(&l, PartitionedTable::SpendEvents).await;
        assert!(parts.contains(&PAST_MONTH.to_owned()), "{parts:?}");
        assert_eq!(parts.len(), 6, "{parts:?}");

        resolve_not_executed(&l, open).await;
        job.run_once(&lease).await.unwrap();
        assert_eq!(
            attached(&l, PartitionedTable::SpendEvents).await,
            months_ahead(PartitionedTable::SpendEvents)
        );
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn size_cap_drops_oldest_months_and_stops_at_open_operations() {
    bounded(async {
        let l = Ledger::open("jobs_p2_size_cap", 2).await;
        let (lock, lease, _) = leases(&l, "partition_maintenance").await;
        attach_past_month(&l).await;
        attach_past_month_2(&l).await;
        raw_spend_event(&l, ts("2020-01-10T00:00:00Z")).await;
        raw_spend_event(&l, ts("2020-02-10T00:00:00Z")).await;
        let open = uncertain_at(&l, ts("2020-02-15T00:00:00Z")).await;

        // Retention never applies; one byte forces the cap down to the open operation's month.
        let mut job = maintenance(&l, 1200);
        job.max_bytes = Some(1);
        job.run_once(&lease).await.unwrap();
        let parts = attached(&l, PartitionedTable::SpendEvents).await;
        assert!(!parts.contains(&PAST_MONTH.to_owned()), "{parts:?}");
        assert!(
            parts.contains(&"spend_events_p202002".to_owned()),
            "{parts:?}"
        );

        // Once it is final, the cap goes down to (never into) the current month.
        resolve_not_executed(&l, open).await;
        job.run_once(&lease).await.unwrap();
        assert_eq!(
            attached(&l, PartitionedTable::SpendEvents).await,
            months_ahead(PartitionedTable::SpendEvents)
        );
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn month_start_writes_never_hit_default() {
    bounded(async {
        let l = Ledger::open("jobs_p2_month_start", 2).await;
        let (lock, lease, _) = leases(&l, "partition_maintenance").await;
        maintenance(&l, DEFAULT_RETENTION_MONTHS)
            .run_once(&lease)
            .await
            .unwrap();
        let next = utc(this_month() + 1.month());
        let last_second = next.checked_sub(1.second()).unwrap();
        let ops = [
            settled_op(&l, batch(&l, "0.10"), Some(last_second), "0.10").await,
            settled_op(&l, batch(&l, "0.10"), Some(next), "0.10").await,
        ];
        let mut landed = Vec::new();
        for op in ops {
            landed.push(
                sqlx::query_scalar!(
                    r#"SELECT tableoid::regclass::text AS "part!" FROM spend_events
                        WHERE operation_id = $1"#,
                    to_uuid(op.ulid())
                )
                .fetch_one(&l.pool)
                .await
                .unwrap(),
            );
        }
        let names = |m: Date| format!("spend_events_p{}", m.strftime("%Y%m"));
        assert_eq!(
            landed,
            [names(this_month()), names(this_month() + 1.month())]
        );
        assert_eq!(default_rows(&l).await, 0);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn archive_moves_old_final_operations() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("jobs_p2_archive", 2).await;
        let (lock, pm_lease, _) = leases(&l, "partition_maintenance").await;
        // Three operations whose January 2020 detail was dropped: two ended in January 2020
        // (eligible, the older first), one ended now, after the first kept partition starts
        // (not eligible until that month's detail is dropped too).
        let expired = expired_detail_ops(&l, &pm_lease, 3).await;
        let (old, second, late) = (expired[0].1, expired[1].1, expired[2].1);
        end_at(&l, old, ts("2020-01-16T00:00:00Z")).await;
        end_at(&l, second, ts("2020-01-17T00:00:00Z")).await;
        let open = uncertain_at(&l, ts("2020-01-20T00:00:00Z")).await;
        let recent = settled_op(&l, batch(&l, "0.10"), None, "0.10").await;
        let before = operation_ids(&l).await;
        assert_eq!(before.len(), 5);
        let lease = lock
            .try_acquire(JobName("billing_archive"))
            .await
            .unwrap()
            .unwrap();

        // Not yet past the fence age: nothing moves.
        let young = archive(&l, 36_500 * DAY);
        assert_eq!(young.name().0, "billing_archive");
        assert_eq!(young.schedule(), Schedule::Every(DAY));
        assert!(young.admin_only());
        assert_eq!(DEFAULT_ARCHIVE_AGE, 30 * DAY);
        assert_eq!(DEFAULT_ARCHIVE_BATCH, 1000);
        young.run_once(&lease).await.unwrap();
        assert_eq!(operation_ids(&l).await, before);

        // One per batch, oldest end first; the later-ended, open and recent ones never move.
        let ids_without = |gone: &[OperationId]| {
            let gone: Vec<_> = gone.iter().map(|op| to_uuid(op.ulid())).collect();
            before
                .iter()
                .copied()
                .filter(|id| !gone.contains(id))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            l.repo
                .archive_batch(&lease, Duration::ZERO, 1)
                .await
                .unwrap(),
            1
        );
        assert_eq!(operation_ids(&l).await, ids_without(&[old]));
        assert_eq!(
            l.repo
                .archive_batch(&lease, Duration::ZERO, 1)
                .await
                .unwrap(),
            1
        );
        assert_eq!(operation_ids(&l).await, ids_without(&[old, second]));
        archive(&l, Duration::ZERO).run_once(&lease).await.unwrap();
        let remaining = operation_ids(&l).await;
        assert_eq!(remaining, ids_without(&[old, second]));
        for kept in [late, open, recent] {
            assert!(remaining.contains(&to_uuid(kept.ulid())));
        }
        let old_id = to_uuid(old.ulid());
        let reservations = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM budget_reservations WHERE operation_id = $1"#,
            old_id
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(reservations, 0);
        let archived = sqlx::query!(
            r#"SELECT tableoid::regclass::text AS "part!", request_month::text AS "month!",
                      final_state
                 FROM billing_operations_archive WHERE operation_id = $1"#,
            old_id
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(archived.len(), 1);
        // The request id is new, so its month is the current one (not the event's, D23).
        assert_eq!(archived[0].month, this_month().to_string());
        assert_eq!(
            archived[0].part,
            format!(
                "billing_operations_archive_p{}",
                this_month().strftime("%Y%m")
            )
        );
        assert_eq!(archived[0].final_state, "settled");
        let tombstones = sqlx::query!(
            r#"SELECT request_month::text AS "month!", final_state, settled_amount
                 FROM billing_operation_tombstones WHERE operation_id = $1"#,
            old_id
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(tombstones.len(), 1);
        assert_eq!(tombstones[0].month, this_month().to_string());
        assert_eq!(tombstones[0].final_state, "settled");
        assert_eq!(
            tombstones[0].settled_amount,
            Some(crate::infra_postgres::billing::dec("0.30"))
        );
        // BEGIN + fence + the archive statement per batch.
        assert_eq!(
            statement_counts(&cap, "billing.archive_txn"),
            vec![counted(3, 0); 4]
        );
        lock.release(&lease).await.unwrap();
        lock.release(&pm_lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn replay_after_archive_is_rejected_by_tombstone() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("jobs_p2_archive_replay", 2).await;
        let (lock, pm_lease, _) = leases(&l, "partition_maintenance").await;
        let (admitted, old) = archivable_op(&l, &pm_lease).await;
        let lease = lock
            .try_acquire(JobName("billing_archive"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            l.repo
                .archive_batch(&lease, Duration::ZERO, 10)
                .await
                .unwrap(),
            1
        );

        assert_eq!(
            l.repo.admit(admitted).await.unwrap_err(),
            AdmitError::Fenced
        );
        let replay = l
            .repo
            .settle(SettlementBatch {
                lease: None,
                items: vec![settlement(
                    &l,
                    old,
                    money("0.30"),
                    SettlementBasis::Authoritative,
                )],
            })
            .await
            .unwrap();
        assert_eq!(
            replay.items[0].outcome,
            SettleOutcome::Existing {
                state: BillingOpState::Settled,
                amount: Some(money("0.30"))
            }
        );
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn").last(),
            Some(&counted(3, 0))
        );
        assert!(operation_ids(&l).await.is_empty());
        lock.release(&lease).await.unwrap();
        lock.release(&pm_lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fenced_job_writes_nothing() {
    bounded(async {
        let l = Ledger::open("jobs_p2_fenced", 2).await;
        let (lock, pm_lease, pm_stale) = leases(&l, "partition_maintenance").await;
        let (_, old) = archivable_op(&l, &pm_lease).await;
        let (archive_lock, archive_lease, archive_stale) = leases(&l, "billing_archive").await;

        let fenced = l
            .repo
            .archive_batch(&archive_stale, Duration::ZERO, 10)
            .await;
        assert!(
            matches!(fenced, Err(BillingError::Fenced(JobError::Fenced { .. }))),
            "{fenced:?}"
        );
        assert_eq!(operation_ids(&l).await, [to_uuid(old.ulid())]);
        let fenced = archive(&l, Duration::ZERO).run_once(&archive_stale).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        assert_eq!(operation_ids(&l).await, [to_uuid(old.ulid())]);

        let repo = PgPartitionMaintenance::new(&l.pools);
        let parts = attached(&l, PartitionedTable::SpendEvents).await;
        let far = utc(this_month() + 10.years());
        let dropped = repo
            .drop_before(&pm_stale, PartitionedTable::SpendEvents, far)
            .await;
        assert!(
            matches!(dropped, Err(JobError::Fenced { .. })),
            "{dropped:?}"
        );
        let ensured = repo
            .ensure(&pm_stale, PartitionedTable::SpendEvents, 6)
            .await;
        assert!(
            matches!(ensured, Err(JobError::Fenced { .. })),
            "{ensured:?}"
        );
        assert_eq!(attached(&l, PartitionedTable::SpendEvents).await, parts);
        let fenced = maintenance(&l, 0).run_once(&pm_stale).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        assert_eq!(attached(&l, PartitionedTable::SpendEvents).await, parts);

        archive_lock.release(&archive_lease).await.unwrap();
        archive_lock.close().await;
        lock.release(&pm_lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn size_cap_keeps_the_previous_month_just_after_month_start() {
    bounded(async {
        let l = Ledger::open("jobs_p2_size_cap_margin", 2).await;
        let (lock, lease, _) = leases(&l, "partition_maintenance").await;
        attach_past_month(&l).await;
        attach_past_month_2(&l).await;
        raw_spend_event(&l, ts("2020-01-10T00:00:00Z")).await;
        raw_spend_event(&l, ts("2020-02-10T00:00:00Z")).await;

        // Half an hour into March 2020 an admission begun in February may still be committing:
        // February stays, only January goes.
        let mut job = maintenance_at(&l, 1200, FixedClock(ts("2020-03-01T00:30:00Z")));
        job.max_bytes = Some(1);
        job.run_once(&lease).await.unwrap();
        let parts = attached(&l, PartitionedTable::SpendEvents).await;
        assert!(!parts.contains(&PAST_MONTH.to_owned()), "{parts:?}");
        assert!(
            parts.contains(&"spend_events_p202002".to_owned()),
            "{parts:?}"
        );

        // Past the margin, February is due as well.
        let mut job = maintenance_at(&l, 1200, FixedClock(ts("2020-03-01T01:30:00Z")));
        job.max_bytes = Some(1);
        job.run_once(&lease).await.unwrap();
        let parts = attached(&l, PartitionedTable::SpendEvents).await;
        assert!(
            !parts.contains(&"spend_events_p202002".to_owned()),
            "{parts:?}"
        );
        assert_eq!(parts, months_ahead(PartitionedTable::SpendEvents));
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}
