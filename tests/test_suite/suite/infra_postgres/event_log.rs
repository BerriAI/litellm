use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, EventId, InstanceId, ModelGroupId, OperationId,
    OrgId, RequestId, TeamId,
};
use litellm_domain::integrations::{EventBody, EventKind, IntegrationScope};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{EVENT_NOTIFY_CHANNEL, EventLogError, EventLogRepo, RangeQuery};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::spans::SpanCapture;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use sqlx::PgPool;
use sqlx::postgres::PgListener;
use ulid::Ulid;
use uuid::Uuid;

use super::bounded;

const JOB: JobName = JobName("outbox_sequencer");
const DAY: SignedDuration = SignedDuration::from_hours(24);

struct TestClock(AtomicI64);

impl TestClock {
    fn at(t: Timestamp) -> Arc<TestClock> {
        Arc::new(TestClock(AtomicI64::new(t.as_microsecond())))
    }

    fn set(&self, t: Timestamp) {
        self.0.store(t.as_microsecond(), Ordering::SeqCst);
    }
}

impl Clock for TestClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    clock: Arc<TestClock>,
    log: PgEventLog,
}

pub(super) fn t0() -> Timestamp {
    "2026-03-10T10:30:00Z".parse().unwrap()
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-event-log".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let clock = TestClock::at(t0());
    let log = PgEventLog::new(&pools, clock.clone());
    Harness {
        _db: db,
        pool,
        pools,
        clock,
        log,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    /// Sets the job's current epoch, as an election would.
    async fn elect(&self, epoch: i64) -> LeaderLease {
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
            JOB.0,
            epoch
        )
        .execute(&self.pool)
        .await
        .unwrap();
        lease(epoch)
    }

    async fn outbox(&self, kind: &str, metadata: Value, dedup_key: Option<&str>) -> Uuid {
        let id = to_uuid(Ulid::new());
        self.outbox_for(id, kind, None, None, metadata, dedup_key)
            .await;
        id
    }

    async fn outbox_for(
        &self,
        id: Uuid,
        kind: &str,
        org: Option<Uuid>,
        team: Option<Uuid>,
        metadata: Value,
        dedup_key: Option<&str>,
    ) {
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata, dedup_key)
             VALUES ($1, $2, $3, $4, $5, $6)",
            id,
            kind,
            org,
            team,
            metadata,
            dedup_key
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn outbox_len(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox"#)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn log_seqs(&self) -> Vec<i64> {
        sqlx::query_scalar!("SELECT seq FROM event_log ORDER BY seq")
            .fetch_all(&self.pool)
            .await
            .unwrap()
    }

    async fn log_event_ids(&self) -> Vec<Uuid> {
        sqlx::query_scalar!("SELECT event_id FROM event_log ORDER BY seq")
            .fetch_all(&self.pool)
            .await
            .unwrap()
    }

    async fn watermark(&self) -> (i64, i64) {
        let r = sqlx::query!("SELECT high, leader_epoch FROM event_log_watermark")
            .fetch_one(&self.pool)
            .await
            .unwrap();
        (r.high, r.leader_epoch)
    }

    /// `xmin/xmax` of the job's lease row and of the watermark: a row lock (`FOR SHARE`,
    /// `FOR UPDATE`) or an update sets them to the transaction id it was assigned.
    async fn row_marks(&self) -> (String, String) {
        let r = sqlx::query!(
            r#"SELECT (SELECT xmin::text || '/' || xmax::text FROM job_runs WHERE job_name = $1)
                        AS "lease!",
                      (SELECT xmin::text || '/' || xmax::text FROM event_log_watermark
                        WHERE singleton) AS "mark!""#,
            JOB.0
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (r.lease, r.mark)
    }

    async fn dedup_expiry_micros(&self, key: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM expires_at) * 1000000)::bigint AS "us!"
               FROM event_dedup WHERE dedup_key = $1"#,
            key
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

fn lease(epoch: i64) -> LeaderLease {
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

pub(crate) fn u(n: u64) -> Ulid {
    Ulid::from_parts(n, u128::from(n))
}

pub(crate) fn usage_event(n: u64, org: Ulid, team: Ulid, key: Option<Ulid>) -> UsageEvent {
    UsageEvent {
        event_id: EventId::new(u(1000 + n)),
        operation_id: OperationId::new(u(2000 + n)),
        request_id: RequestId::from_ulid(u(3000 + n)),
        attempt_index: 0,
        part_index: 0,
        slot: Slot::PRIMARY,
        role: OperationRole::Primary,
        origin: UsageOrigin::User,
        parent_operation_id: None,
        parent_request_id: None,
        org: OrgId::new(org),
        team: TeamId::new(team),
        project: None,
        key: key.map(ApiKeyId::new),
        user: None,
        end_user: None,
        tags: vec![],
        resource: ResourceRef::ModelGroup(ModelGroupId::new(u(6))),
        charge: ChargePolicy::Billable,
        settlement_basis: Some(SettlementBasis::Authoritative),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(u(7)),
            overrides: OverridesRevision(3),
        },
        cost: Money::new(Decimal::new(12, 2)),
        price_missing: false,
        status: UsageEventStatus::Settled,
        detail: UsageDetail::Llm {
            requested_group: ModelGroupId::new(u(6)),
            served_group: ModelGroupId::new(u(6)),
            deployment: DeploymentId::new(u(8)),
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage::default(),
            cache_hit: false,
        },
        session_id: None,
        credential_source: Some(CredentialSource::Deployment),
        event_at: t0(),
        trace: None,
        timeline: None,
        error: None,
        adjusts_event_id: None,
        controls: None,
        imported: false,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
    }
}

impl Harness {
    async fn outbox_usage(&self, ev: &UsageEvent) {
        self.outbox_for(
            to_uuid(ev.event_id.ulid()),
            "usage",
            Some(to_uuid(ev.org.ulid())),
            Some(to_uuid(ev.team.ulid())),
            serde_json::to_value(ev).unwrap(),
            None,
        )
        .await;
    }
}

#[tokio::test]
async fn sequence_assigns_dense_seq_and_empties_outbox() {
    bounded(async {
        let h = harness("event_log_dense").await;
        let lease = h.elect(1).await;
        let mut ids = Vec::new();
        for _ in 0..10 {
            ids.push(h.outbox("ops", json!({"alert_type": "x"}), None).await);
        }

        let first = h.log.sequence_batch(&lease, 4).await.unwrap();
        assert_eq!((first.moved, first.deduplicated, first.high), (4, 0, 4));
        assert_eq!(h.outbox_len().await, 6, "the limit bounds the batch");
        let rest = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((rest.moved, rest.high), (6, 10));

        assert_eq!(h.log_seqs().await, (1..=10).collect::<Vec<i64>>());
        assert_eq!(h.log_event_ids().await, ids, "outbox order is kept");
        assert_eq!(h.outbox_len().await, 0);
        assert_eq!(h.watermark().await, (10, 1));
        assert_eq!(h.log.watermark().await.unwrap(), 10);

        let row = sqlx::query!(
            r#"SELECT event_day::text AS "day!",
                      (extract(epoch FROM sequenced_at) * 1000000)::bigint AS "at!"
               FROM event_log WHERE seq = 1"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(row.day, "2026-03-10");
        assert_eq!(row.at, t0().as_microsecond(), "sequenced_at is written");

        let empty = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((empty.moved, empty.deduplicated, empty.high), (0, 0, 10));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn sequencing_keeps_the_outbox_insert_time_as_enqueued_at() {
    bounded(async {
        let h = harness("event_log_enqueued_at").await;
        let lease = h.elect(1).await;
        let id = h.outbox("ops", json!({"alert_type": "x"}), None).await;
        let created = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM created_at) * 1000000)::bigint AS "us!"
               FROM event_outbox WHERE event_id = $1"#,
            id
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();

        h.log.sequence_batch(&lease, 10).await.unwrap();
        let row = sqlx::query!(
            r#"SELECT (extract(epoch FROM enqueued_at) * 1000000)::bigint AS "enqueued!",
                      (extract(epoch FROM sequenced_at) * 1000000)::bigint AS "sequenced!"
               FROM event_log WHERE event_id = $1"#,
            id
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(
            row.enqueued, created,
            "enqueued_at is the outbox row's created_at"
        );
        assert_eq!(row.sequenced, t0().as_microsecond());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn seq_stays_dense_after_a_rolled_back_batch() {
    bounded(async {
        let h = harness("event_log_rollback").await;
        let lease = h.elect(1).await;
        for _ in 0..5 {
            h.outbox("ops", json!({}), None).await;
        }
        // The outbox delete is the statement after the log insert: failing it rolls the whole
        // batch back.
        sqlx::query!(
            "CREATE FUNCTION p8_fail_delete() RETURNS trigger LANGUAGE plpgsql AS
               $$ BEGIN RAISE EXCEPTION 'injected failure'; END $$"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER p8_fail_delete BEFORE DELETE ON event_outbox
               FOR EACH STATEMENT EXECUTE FUNCTION p8_fail_delete()"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let failed = h.log.sequence_batch(&lease, 100).await;
        assert!(matches!(failed, Err(EventLogError::Db(_))), "{failed:?}");
        assert!(h.log_seqs().await.is_empty());
        assert_eq!(h.watermark().await, (0, 0));
        assert_eq!(h.outbox_len().await, 5);

        sqlx::query!("DROP TRIGGER p8_fail_delete ON event_outbox")
            .execute(&h.pool)
            .await
            .unwrap();
        let outcome = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((outcome.moved, outcome.high), (5, 5));
        assert_eq!(
            h.log_seqs().await,
            vec![1, 2, 3, 4, 5],
            "no number was burned"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn two_sequencers_never_interleave() {
    bounded(async {
        let h = harness("event_log_two_sequencers").await;
        let lease = h.elect(1).await;
        let mut ids = Vec::new();
        for _ in 0..100 {
            ids.push(h.outbox("ops", json!({}), None).await);
        }
        let other = PgEventLog::new(&h.pools, h.clock.clone());
        let (a, b) = tokio::join!(
            h.log.sequence_batch(&lease, 50),
            other.sequence_batch(&lease, 50)
        );
        assert_eq!((a.unwrap().moved, b.unwrap().moved), (50, 50));
        assert_eq!(h.log_seqs().await, (1..=100).collect::<Vec<i64>>());
        assert_eq!(
            h.log_event_ids().await,
            ids,
            "each batch took the next contiguous slice of the outbox"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn fenced_old_epoch_cannot_commit() {
    bounded(async {
        let h = harness("event_log_fenced").await;
        let old = h.elect(1).await;
        for _ in 0..3 {
            h.outbox("ops", json!({}), None).await;
        }
        let current = h.elect(2).await;

        let fenced = h.log.sequence_batch(&old, 100).await;
        assert!(
            matches!(
                fenced,
                Err(EventLogError::Job(JobError::Fenced { mine, current }))
                    if mine == LeaderEpoch(1) && current == LeaderEpoch(2)
            ),
            "{fenced:?}"
        );
        assert_eq!(h.outbox_len().await, 3, "no half batch is left behind");
        assert!(h.log_seqs().await.is_empty());

        // The watermark remembers the epoch that last wrote it.
        sqlx::query!("UPDATE event_log_watermark SET leader_epoch = 5")
            .execute(&h.pool)
            .await
            .unwrap();
        let stale = h.log.sequence_batch(&current, 100).await;
        assert!(
            matches!(
                stale,
                Err(EventLogError::Job(JobError::Fenced { mine, current }))
                    if mine == LeaderEpoch(2) && current == LeaderEpoch(5)
            ),
            "{stale:?}"
        );
        let newer = h.elect(6).await;
        assert_eq!(h.log.sequence_batch(&newer, 100).await.unwrap().moved, 3);
        assert_eq!(h.watermark().await, (3, 6));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn idle_polls_lock_no_row_and_assign_no_transaction_id() {
    bounded(async {
        let h = harness("event_log_idle_no_xid").await;
        let lease = h.elect(1).await;
        let before = h.row_marks().await;
        for _ in 0..20 {
            let idle = h.log.sequence_batch(&lease, 100).await.unwrap();
            assert_eq!((idle.moved, idle.deduplicated, idle.high), (0, 0, 0));
        }
        assert_eq!(
            h.row_marks().await,
            before,
            "an idle poll locked or wrote the lease or the watermark"
        );
        assert_eq!(
            h.watermark().await,
            (0, 0),
            "the new epoch waits for the first batch"
        );

        h.outbox("ops", json!({}), None).await;
        assert_eq!(h.log.sequence_batch(&lease, 100).await.unwrap().moved, 1);
        assert_eq!(h.watermark().await, (1, 1));
        let after_batch = h.row_marks().await;
        assert_ne!(
            after_batch, before,
            "a batch locks the lease and the watermark"
        );
        for _ in 0..20 {
            assert_eq!(h.log.sequence_batch(&lease, 100).await.unwrap().high, 1);
        }
        assert_eq!(h.row_marks().await, after_batch);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_fenced_idle_leader_writes_nothing_and_is_fenced_once_rows_exist() {
    bounded(async {
        let h = harness("event_log_fenced_idle").await;
        let old = h.elect(1).await;
        h.elect(2).await;
        let before = h.row_marks().await;
        let idle = h.log.sequence_batch(&old, 100).await.unwrap();
        assert_eq!((idle.moved, idle.deduplicated), (0, 0));
        assert_eq!(h.row_marks().await, before);

        h.outbox("ops", json!({}), None).await;
        let fenced = h.log.sequence_batch(&old, 100).await;
        assert!(
            matches!(
                fenced,
                Err(EventLogError::Job(JobError::Fenced { mine, current }))
                    if mine == LeaderEpoch(1) && current == LeaderEpoch(2)
            ),
            "{fenced:?}"
        );
        assert_eq!(h.outbox_len().await, 1);
        assert_eq!(h.watermark().await, (0, 0));
        h.close().await;
    })
    .await;
}

/// The `xmin` of the watermark row: a write changes it, a row lock does not.
async fn watermark_xmin(h: &Harness) -> String {
    let (_, mark) = h.row_marks().await;
    mark.split('/').next().unwrap().to_owned()
}

/// A new leader whose plain read sees rows that another session holds locked moves nothing; its
/// epoch still reaches the watermark, so an older leader is fenced from then on, and a second
/// such poll at the same epoch does not write the watermark again (user ruling 2026-12-05).
#[tokio::test]
async fn a_new_epoch_reaches_the_watermark_when_every_outbox_row_is_locked_elsewhere() {
    bounded(async {
        let h = harness("event_log_locked_rows_epoch").await;
        let lease = h.elect(1).await;
        h.outbox("ops", json!({}), None).await;
        let mut holder = h.pool.begin().await.unwrap();
        sqlx::query!("SELECT created_seq FROM event_outbox FOR UPDATE")
            .fetch_all(&mut *holder)
            .await
            .unwrap();

        let first = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((first.moved, first.deduplicated, first.high), (0, 0, 0));
        assert_eq!(
            h.watermark().await,
            (0, 1),
            "the new epoch is recorded although no row moved"
        );
        let written = watermark_xmin(&h).await;
        let again = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((again.moved, again.high), (0, 0));
        assert_eq!(
            watermark_xmin(&h).await,
            written,
            "the same epoch does not write the watermark again"
        );

        holder.rollback().await.unwrap();
        assert_eq!(h.log.sequence_batch(&lease, 100).await.unwrap().moved, 1);
        assert_eq!(h.watermark().await, (1, 1));
        h.close().await;
    })
    .await;
}

/// A new leader whose batch holds only duplicates moves nothing; its epoch still reaches the
/// watermark, and a later batch of only duplicates at the same epoch does not write it again.
#[tokio::test]
async fn a_new_epoch_reaches_the_watermark_with_a_batch_of_only_duplicates() {
    bounded(async {
        let h = harness("event_log_duplicates_epoch").await;
        let first = h.elect(1).await;
        let key = "budget_alert:team:1:month:2026-03-01:80";
        let meta = json!({"period_type": "month"});
        h.outbox("budget_alert", meta.clone(), Some(key)).await;
        assert_eq!(h.log.sequence_batch(&first, 100).await.unwrap().moved, 1);
        assert_eq!(h.watermark().await, (1, 1));

        let second = h.elect(2).await;
        h.outbox("budget_alert", meta.clone(), Some(key)).await;
        let dup = h.log.sequence_batch(&second, 100).await.unwrap();
        assert_eq!((dup.moved, dup.deduplicated, dup.high), (0, 1, 1));
        assert_eq!(
            h.watermark().await,
            (1, 2),
            "the new epoch is recorded with a batch of only duplicates"
        );
        let written = watermark_xmin(&h).await;
        h.outbox("budget_alert", meta, Some(key)).await;
        let again = h.log.sequence_batch(&second, 100).await.unwrap();
        assert_eq!((again.moved, again.deduplicated, again.high), (0, 1, 1));
        assert_eq!(
            watermark_xmin(&h).await,
            written,
            "the same epoch does not write the watermark again"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn duplicate_dedup_key_is_dropped_not_logged() {
    bounded(async {
        let h = harness("event_log_dedup").await;
        let lease = h.elect(1).await;
        let key = "budget_alert:team:1:month:2026-03-01:80";
        let meta = json!({"period_type": "month"});
        let first = h.outbox("budget_alert", meta.clone(), Some(key)).await;
        assert_eq!(h.log.sequence_batch(&lease, 100).await.unwrap().moved, 1);

        // The sequencer has moved the row away, so the outbox index no longer sees it.
        h.outbox("budget_alert", meta, Some(key)).await;
        let again = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((again.moved, again.deduplicated, again.high), (0, 1, 1));
        assert_eq!(h.log_event_ids().await, vec![first]);
        assert_eq!(
            h.outbox_len().await,
            0,
            "the duplicate is removed from the outbox"
        );
        let pinned = sqlx::query_scalar!(
            "SELECT first_seq FROM event_dedup WHERE dedup_key = $1",
            key
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(
            pinned, 1,
            "the dedup entry points at the seq of the logged event"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn expired_but_uncleaned_dedup_row_does_not_swallow_a_new_event() {
    bounded(async {
        let h = harness("event_log_dedup_expired").await;
        let lease = h.elect(1).await;
        let key = "ops:disk:1";
        h.outbox("ops", json!({}), Some(key)).await;
        h.log.sequence_batch(&lease, 100).await.unwrap();

        h.clock.set(t0() + DAY * 33);
        h.outbox("ops", json!({}), Some(key)).await;
        let later = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((later.moved, later.deduplicated, later.high), (1, 0, 2));
        assert_eq!(h.log_seqs().await, vec![1, 2]);
        let refreshed = (t0() + DAY * 33 + DAY * 7).as_microsecond();
        assert_eq!(h.dedup_expiry_micros(key).await, refreshed);
        let pinned = sqlx::query_scalar!(
            "SELECT first_seq FROM event_dedup WHERE dedup_key = $1",
            key
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(pinned, 2);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn dedup_row_expires_with_the_retention_window() {
    bounded(async {
        let h = harness("event_log_dedup_retention").await;
        let log = PgEventLog::new(&h.pools, h.clock.clone())
            .with_retention(Duration::from_secs(86_400 * 3));
        let lease = h.elect(1).await;
        h.outbox("ops", json!({}), Some("ops:a")).await;
        log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!(
            h.dedup_expiry_micros("ops:a").await,
            (t0() + DAY * 3).as_microsecond(),
            "a kind without its own window lives for the retention"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn dedup_expiry_follows_kind_window() {
    bounded(async {
        let h = harness("event_log_dedup_window").await;
        let lease = h.elect(1).await;
        let month = ("budget_alert:o:month:80", json!({"period_type": "month"}));
        let day = ("budget_alert:o:day:80", json!({"period_type": "day"}));
        for (key, meta) in [&month, &day] {
            h.outbox("budget_alert", meta.clone(), Some(key)).await;
        }
        assert_eq!(h.log.sequence_batch(&lease, 100).await.unwrap().moved, 2);

        h.clock.set(t0() + DAY * 8);
        for (key, meta) in [&month, &day] {
            h.outbox("budget_alert", meta.clone(), Some(key)).await;
        }
        let eight_days = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!(
            (eight_days.moved, eight_days.deduplicated),
            (1, 1),
            "the month-period alert is still remembered, the day-period one (retention floor 7 days) is not"
        );
        assert_eq!(h.log_event_ids().await.len(), 3);

        h.clock.set(t0() + DAY * 33);
        h.outbox("budget_alert", month.1.clone(), Some(month.0)).await;
        let later = h.log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!((later.moved, later.deduplicated), (1, 0));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn read_range_by_org_uses_org_index() {
    bounded(async {
        let h = harness("event_log_org_index").await;
        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, org_id, metadata)
             SELECT g, current_date, gen_random_uuid(), 'ops',
                    ('00000000-0000-0000-0000-' || lpad((g % 200)::text, 12, '0'))::uuid, '{}'::jsonb
               FROM generate_series(1, 30000) g"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!("ANALYZE event_log")
            .execute(&h.pool)
            .await
            .unwrap();

        let plan: Vec<Option<String>> = sqlx::query_scalar!(
            "EXPLAIN SELECT seq, event_id, kind, org_id, team_id, key_id, metadata FROM event_log
              WHERE org_id = '00000000-0000-0000-0000-000000000007'::uuid
                AND seq > 0 AND seq <= 30000
                AND (cardinality('{}'::text[]) = 0 OR kind = ANY('{}'::text[]))
              ORDER BY seq LIMIT 100"
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        let plan = plan.into_iter().flatten().collect::<Vec<_>>().join("\n");
        assert!(plan.contains("org_id_seq_idx"), "{plan}");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn key_id_is_filled_from_usage_events() {
    bounded(async {
        let h = harness("event_log_key_id").await;
        let lease = h.elect(1).await;
        let with_key = usage_event(1, u(4), u(5), Some(u(9)));
        let without_key = usage_event(2, u(4), u(5), None);
        h.outbox_usage(&with_key).await;
        h.outbox_usage(&without_key).await;
        h.outbox("ops", json!({"key": "key_not_a_usage_event"}), None)
            .await;
        h.log.sequence_batch(&lease, 100).await.unwrap();

        let keys = sqlx::query_scalar!("SELECT key_id FROM event_log ORDER BY seq")
            .fetch_all(&h.pool)
            .await
            .unwrap();
        assert_eq!(keys, vec![Some(to_uuid(u(9))), None, None]);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn read_range_filters_by_scope_kind_and_bounds() {
    bounded(async {
        let h = harness("event_log_read_range").await;
        let lease = h.elect(1).await;
        let (o1, o2, t1, t2) = (u(41), u(42), u(51), u(52));
        for (n, org, team, key) in [
            (1, o1, t1, u(91)),
            (2, o1, t1, u(92)),
            (3, o2, t2, u(93)),
        ] {
            h.outbox_usage(&usage_event(n, org, team, Some(key))).await;
        }
        h.outbox("ops", json!({"alert_type": "x"}), None).await;
        h.log.sequence_batch(&lease, 100).await.unwrap();

        let read = |scope: IntegrationScope, kinds: Vec<EventKind>, after: u64, up_to: u64, limit: u32| {
            let log = h.log.clone();
            async move {
                let q = RangeQuery {
                    scope,
                    kinds,
                    after_seq: after,
                    up_to_seq: up_to,
                    limit,
                };
                log.read_range(&q)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|e| e.seq)
                    .collect::<Vec<u64>>()
            }
        };
        let (org1, org2) = (OrgId::new(o1), OrgId::new(o2));
        let (team1, key92) = (TeamId::new(t1), ApiKeyId::new(u(92)));
        assert_eq!(read(IntegrationScope::Global, vec![], 0, 10, 100).await, [1, 2, 3, 4]);
        assert_eq!(read(IntegrationScope::Org(org1), vec![], 0, 10, 100).await, [1, 2]);
        assert_eq!(read(IntegrationScope::Org(org2), vec![], 0, 10, 100).await, [3]);
        assert_eq!(
            read(IntegrationScope::Team { org: org1, team: team1 }, vec![], 0, 10, 100).await,
            [1, 2]
        );
        assert!(
            read(IntegrationScope::Team { org: org2, team: team1 }, vec![], 0, 10, 100)
                .await
                .is_empty(),
            "a team id of another organization matches nothing"
        );
        assert_eq!(
            read(IntegrationScope::Key { org: org1, team: team1, key: key92 }, vec![], 0, 10, 100).await,
            [2]
        );
        assert_eq!(read(IntegrationScope::Global, vec![EventKind::Ops], 0, 10, 100).await, [4]);
        assert_eq!(
            read(IntegrationScope::Global, vec![EventKind::Ops, EventKind::Usage], 0, 10, 100)
                .await,
            [1, 2, 3, 4]
        );
        assert_eq!(read(IntegrationScope::Global, vec![], 1, 3, 100).await, [2, 3]);
        assert_eq!(read(IntegrationScope::Global, vec![], 0, 10, 2).await, [1, 2]);

        let events = h
            .log
            .read_range(&RangeQuery {
                scope: IntegrationScope::Key { org: org1, team: team1, key: key92 },
                kinds: vec![EventKind::Usage],
                after_seq: 0,
                up_to_seq: 10,
                limit: 10,
            })
            .await
            .unwrap();
        let [event] = events.as_slice() else {
            panic!("expected one event, got {events:?}");
        };
        assert_eq!(event.key, Some(key92));
        assert_eq!(event.org, Some(org1));
        assert_eq!(event.team, Some(team1));
        assert!(matches!(&event.body, EventBody::Usage(usage) if usage.event_id == EventId::new(u(1002))));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn notify_fires_after_commit_with_high_watermark() {
    bounded(async {
        let h = harness("event_log_notify").await;
        let lease = h.elect(1).await;
        let mut listener = PgListener::connect_with(&h.pool).await.unwrap();
        listener.listen(EVENT_NOTIFY_CHANNEL).await.unwrap();
        for _ in 0..3 {
            h.outbox("ops", json!({}), None).await;
        }
        h.log.sequence_batch(&lease, 2).await.unwrap();
        let first = tokio::time::timeout(Duration::from_secs(5), listener.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.payload(), "2");
        h.log.sequence_batch(&lease, 2).await.unwrap();
        let second = tokio::time::timeout(Duration::from_secs(5), listener.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.payload(), "3");
        let quiet = h.log.sequence_batch(&lease, 2).await.unwrap();
        assert_eq!(quiet.moved, 0);
        assert!(
            tokio::time::timeout(Duration::from_millis(300), listener.recv())
                .await
                .is_err(),
            "an empty batch notifies nobody"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn batch_of_5000_commits_in_one_transaction() {
    bounded(async {
        let h = harness("event_log_5000").await;
        let lease = h.elect(1).await;
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata)
             SELECT gen_random_uuid(), 'ops', '{}'::jsonb FROM generate_series(1, 5000)"
        )
        .execute(&h.pool)
        .await
        .unwrap();

        let outcome = h.log.sequence_batch(&lease, 5000).await.unwrap();
        assert_eq!((outcome.moved, outcome.high), (5000, 5000));
        let shape = sqlx::query!(
            r#"SELECT count(*) AS "rows!", min(seq) AS "min!", max(seq) AS "max!",
                      count(DISTINCT xmin::text) AS "writers!"
               FROM event_log"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!((shape.rows, shape.min, shape.max), (5000, 1, 5000));
        assert_eq!(shape.writers, 1, "every row was written by one transaction");
        assert_eq!(h.outbox_len().await, 0);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn sequencer_batch_span_carries_rows_and_ms() {
    bounded(async {
        let cap = SpanCapture::install();
        let h = harness("event_log_span").await;
        let lease = h.elect(1).await;
        let key = "budget_alert:s:1";
        h.outbox("budget_alert", json!({"period_type": "day"}), Some(key))
            .await;
        h.outbox("ops", json!({}), None).await;
        h.log.sequence_batch(&lease, 100).await.unwrap();
        h.outbox("budget_alert", json!({"period_type": "day"}), Some(key))
            .await;
        h.log.sequence_batch(&lease, 100).await.unwrap();

        let spans = cap.closed("outbox.sequencer_batch");
        assert_eq!(spans.len(), 2);
        let field = |i: usize, name: &str| spans[i].get(name).cloned().unwrap_or_default();
        assert_eq!(
            (field(0, "rows"), field(0, "deduplicated"), field(0, "high")),
            ("2".to_owned(), "0".to_owned(), "2".to_owned())
        );
        assert_eq!(
            (field(1, "rows"), field(1, "deduplicated"), field(1, "high")),
            ("1".to_owned(), "1".to_owned(), "2".to_owned())
        );
        for (i, span) in spans.iter().enumerate() {
            assert!(field(i, "elapsed_ms").parse::<u64>().is_ok(), "{span:?}");
        }
        h.close().await;
    })
    .await;
}
