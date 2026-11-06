//! Controlled integrations while the license does not cover them, on the real event log,
//! cursors and dead letters (design §8.17.13, plan D17): an unlicensed destination is parked on
//! its cursor without failures or dead letters, licensed ones are unaffected, a restored license
//! resumes delivery in the original order, the hourly sweeper evicts beyond the deferral limits
//! with a gap, a metric and an alert, and core kinds never reach the gate.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::SystemClock;
use litellm_app::integrations::{EntitlementSweeper, ReplayError, resume_entitled};
use litellm_app::jobs::{Job, Schedule};
use litellm_domain::ids::{EventId, InstanceId, IntegrationId, OrgId};
use litellm_domain::integrations::{
    BatchPolicy, EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::{PgDeferredBacklog, PgOpsAlertWriter};
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{
    DeferredBacklogRepo, DeferredEviction, DeferredLimits, DeliveryEntitlement, DlqEntry, DlqRepo,
    EventLogRepo, GapReason, GapRepo, RangeQuery,
};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_destination::FakeDestination;
use litellm_test_suite::tenant::FixtureIds;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

use super::delivery::{Env, Recorder, Rig, ScaledClock, WIDE, eventually, org_scope, setup, start};
use crate::support::bounded;

const SWEEPER: JobName = JobName("entitlement_sweeper");
const SEVEN_DAYS: Duration = Duration::from_secs(7 * 86_400);
const ONE_GIB: u64 = 1 << 30;
const UNREACHABLE: &str = "http://127.0.0.1:9/ingest";
const PARKED: &str = "deferred_unlicensed";

const SMALL_BATCHES: BatchPolicy = BatchPolicy {
    max_events: 7,
    max_bytes: 4 * 1024 * 1024,
    max_linger: Duration::ZERO,
};

struct SwitchGate {
    open: Mutex<Vec<FeatureId>>,
    everything: AtomicBool,
    calls: Mutex<Vec<(FeatureId, String)>>,
}

impl SwitchGate {
    fn closed() -> Arc<SwitchGate> {
        Arc::new(SwitchGate {
            open: Mutex::new(Vec::new()),
            everything: AtomicBool::new(false),
            calls: Mutex::new(Vec::new()),
        })
    }

    fn allow(&self, feature: FeatureId) {
        self.open
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(feature);
    }

    fn allow_everything(&self) {
        self.everything.store(true, Ordering::SeqCst);
    }

    fn calls(&self) -> Vec<(FeatureId, String)> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl DeliveryEntitlement for SwitchGate {
    fn entitled(&self, feature: FeatureId, scope_key: &str) -> bool {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((feature, scope_key.to_owned()));
        self.everything.load(Ordering::SeqCst)
            || self
                .open
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&feature)
    }
}

struct NoAlerts;

impl OpsAlertWriter for NoAlerts {
    fn emit<'a>(&'a self, _alert: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

struct NoEvictions;

impl DeferredBacklogRepo for NoEvictions {
    fn evict<'a>(
        &'a self,
        _lease: &'a LeaderLease,
        _now: Timestamp,
        _limits: DeferredLimits,
    ) -> BoxFuture<'a, Result<Vec<DeferredEviction>, JobError>> {
        Box::pin(async { Ok(Vec::new()) })
    }
}

async fn wait_state(env: &Env, id: IntegrationId, state: &'static str) {
    eventually("the cursor state", || async move {
        env.cursor(id).await.state == state
    })
    .await;
}

async fn wait_epoch(env: &Env, id: IntegrationId, epoch: i64) {
    eventually("the lease epoch", || async move {
        env.cursor(id).await.lease_epoch >= epoch
    })
    .await;
}

async fn elect(pool: &PgPool, job: JobName, epoch: i64) -> LeaderLease {
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
         ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        job.0,
        epoch
    )
    .execute(pool)
    .await
    .unwrap();
    LeaderLease {
        job,
        epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

fn sweeper(
    env: &Env,
    recorder: &Arc<Recorder>,
    limits: DeferredLimits,
) -> EntitlementSweeper<PgDeferredBacklog> {
    EntitlementSweeper::new(
        PgDeferredBacklog::new(&env.pools),
        Arc::new(PgOpsAlertWriter::new(&env.pools, Arc::new(SystemClock))),
        recorder.clone(),
        Arc::new(SystemClock),
        limits,
    )
}

fn limits(capacity_bytes: u64) -> DeferredLimits {
    DeferredLimits {
        retention: SEVEN_DAYS,
        capacity_bytes,
    }
}

async fn force_state(pool: &PgPool, id: IntegrationId, state: &str, seq: i64) {
    sqlx::query!(
        "UPDATE integration_cursors SET state = $2, cursor_seq = $3 WHERE integration_id = $1",
        to_uuid(id.ulid()),
        state,
        seq
    )
    .execute(pool)
    .await
    .unwrap();
}

/// Appends `from..=to` for `owner` (or no owner), `age_days` old, and moves the watermark.
async fn log_aged(env: &Env, from: i64, to: i64, age_days: i32, owner: Option<&FixtureIds>) {
    sqlx::query!(
        "INSERT INTO event_log (seq, event_day, event_id, kind, org_id, team_id, metadata, sequenced_at)
         SELECT s, current_date, gen_random_uuid(), 'ops', $3::uuid, $4::uuid,
                jsonb_build_object('n', s), now() - make_interval(days => $5)
           FROM generate_series($1::bigint, $2::bigint) s",
        from,
        to,
        owner.map(|ids| to_uuid(ids.org)),
        owner.map(|ids| to_uuid(ids.team)),
        age_days
    )
    .execute(&env.pool)
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE event_log_watermark SET high = GREATEST(high, $1)",
        to
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

async fn dlq_rows(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM integration_dlq"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

async fn log_bytes(pool: &PgPool, from: i64, to: i64) -> u64 {
    let bytes = sqlx::query_scalar!(
        r#"SELECT COALESCE(sum(pg_column_size(e.*)), 0)::bigint AS "n!"
             FROM event_log e WHERE seq BETWEEN $1 AND $2"#,
        from,
        to
    )
    .fetch_one(pool)
    .await
    .unwrap();
    u64::try_from(bytes).unwrap()
}

async fn gap_rows(pool: &PgPool, id: IntegrationId) -> Vec<(i64, i64, String)> {
    sqlx::query!(
        "SELECT from_seq, to_seq, reason FROM integration_gaps
          WHERE integration_id = $1 ORDER BY from_seq",
        to_uuid(id.ulid())
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.from_seq, row.to_seq, row.reason))
    .collect()
}

fn evicted(recorder: &Recorder) -> Vec<(String, u64)> {
    recorder
        .deferred
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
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

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unlicensed_destination_is_deferred_without_retries_or_dlq() {
    bounded(async {
        let env = setup("entitlement_deferred").await;
        let fake = FakeDestination::start().await.unwrap();
        let recorder = Arc::new(Recorder::default());
        let gate = SwitchGate::closed();
        let id = env
            .add_kind(
                "gcs",
                IntegrationKind::GcsBucket,
                IntegrationScope::Global,
                &fake.endpoint(),
            )
            .await;
        env.log_events(1, 20, None, false, false).await;
        let running = start(
            env.worker(
                Rig::new(WIDE)
                    .entitlement(gate.clone())
                    .metrics(recorder.clone()),
            ),
        );
        wait_state(&env, id, PARKED).await;
        running.stop().await;

        let cursor = env.cursor(id).await;
        assert_eq!(cursor.cursor_seq, 0, "the cursor stays where it was");
        assert_eq!(cursor.consecutive_failures, 0);
        assert_eq!(cursor.breaker_state, "closed");
        assert_eq!(cursor.last_error, None);
        assert!(!cursor.leased, "the lease is released");
        assert!(
            fake.received().is_empty(),
            "nothing is sent while unlicensed"
        );
        assert_eq!(dlq_rows(&env.pool).await, 0);
        assert!(
            recorder.outcomes().is_empty(),
            "no delivery outcome is counted"
        );
        assert!(
            gate.calls()
                .iter()
                .all(|(feature, _)| *feature == FeatureId::CallbackGcsBucket)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deferred_events_do_not_count_as_retries() {
    bounded(async {
        let env = setup("entitlement_not_retries").await;
        let fake = FakeDestination::start().await.unwrap();
        let recorder = Arc::new(Recorder::default());
        let id = env
            .add_kind(
                "azure",
                IntegrationKind::AzureBlob,
                IntegrationScope::Global,
                &fake.endpoint(),
            )
            .await;
        env.log_events(1, 5, None, false, false).await;
        let running = start(
            env.worker(
                Rig::new(WIDE)
                    .clock(ScaledClock::new(120))
                    .entitlement(SwitchGate::closed())
                    .metrics(recorder.clone()),
            ),
        );
        wait_epoch(&env, id, 4).await;
        running.stop().await;

        let cursor = env.cursor(id).await;
        assert_eq!(cursor.state, PARKED);
        assert_eq!(cursor.consecutive_failures, 0);
        assert_eq!(cursor.breaker_state, "closed");
        assert_eq!(cursor.cursor_seq, 0);
        assert!(recorder.outcomes().is_empty());
        assert_eq!(dlq_rows(&env.pool).await, 0);
        assert!(fake.received().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn licensed_destinations_are_unaffected_by_unlicensed_ones() {
    bounded(async {
        let env = setup("entitlement_isolated").await;
        let blocked = FakeDestination::start().await.unwrap();
        let licensed = FakeDestination::start().await.unwrap();
        let core = FakeDestination::start().await.unwrap();
        let gate = SwitchGate::closed();
        gate.allow(FeatureId::CallbackAzureBlob);
        let gcs = env
            .add_kind(
                "gcs",
                IntegrationKind::GcsBucket,
                IntegrationScope::Global,
                &blocked.endpoint(),
            )
            .await;
        let azure = env
            .add_kind(
                "azure",
                IntegrationKind::AzureBlob,
                IntegrationScope::Global,
                &licensed.endpoint(),
            )
            .await;
        let generic = env
            .add("generic", IntegrationScope::Global, &core.endpoint())
            .await;
        env.log_events(1, 30, None, false, false).await;
        let running = start(env.worker(Rig::new(SMALL_BATCHES).entitlement(gate)));
        env.wait_cursor(azure, 30).await;
        env.wait_cursor(generic, 30).await;
        wait_state(&env, gcs, PARKED).await;
        running.stop().await;

        let ids: Vec<String> = env.event_ids().await.into_values().collect();
        assert_eq!(licensed.accepted_ids(), ids);
        assert_eq!(core.accepted_ids(), ids);
        assert!(blocked.received().is_empty());
        assert_eq!(env.cursor(azure).await.state, "active");
        assert_eq!(env.cursor(gcs).await.cursor_seq, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn reauthorization_resumes_in_original_order_at_least_once() {
    bounded(async {
        let env = setup("entitlement_resume").await;
        let fake = FakeDestination::start().await.unwrap();
        let gate = SwitchGate::closed();
        let id = env
            .add_kind(
                "pubsub",
                IntegrationKind::GcsPubsub,
                IntegrationScope::Global,
                &fake.endpoint(),
            )
            .await;
        env.log_events(1, 40, None, false, false).await;
        let running = start(env.worker(Rig::new(SMALL_BATCHES).entitlement(gate.clone())));
        wait_state(&env, id, PARKED).await;
        env.log_events(41, 50, None, false, false).await;
        assert!(fake.received().is_empty());

        let repo = env.repo();
        let moved = resume_entitled(&repo, gate.as_ref(), SystemClock.now())
            .await
            .unwrap();
        assert_eq!(moved, 0, "an unlicensed kind stays parked");
        assert_eq!(env.cursor(id).await.state, PARKED);

        gate.allow(FeatureId::CallbackGcsPubsub);
        let moved = resume_entitled(&repo, gate.as_ref(), SystemClock.now())
            .await
            .unwrap();
        assert_eq!(moved, 1);
        env.wait_cursor(id, 50).await;
        running.stop().await;

        let expected: Vec<String> = env.event_ids().await.into_values().collect();
        assert_eq!(expected.len(), 50);
        assert_eq!(
            fake.delivered_ids(),
            expected,
            "every event arrives once, in log order"
        );
        let cursor = env.cursor(id).await;
        assert_eq!(cursor.state, "active");
        assert_eq!(cursor.consecutive_failures, 0);
        assert_eq!(dlq_rows(&env.pool).await, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_restored_license_is_picked_up_at_the_next_recheck_without_a_reload() {
    bounded(async {
        let env = setup("entitlement_recheck").await;
        let fake = FakeDestination::start().await.unwrap();
        let gate = SwitchGate::closed();
        let id = env
            .add_kind(
                "gcs",
                IntegrationKind::GcsBucket,
                IntegrationScope::Global,
                &fake.endpoint(),
            )
            .await;
        env.log_events(1, 12, None, false, false).await;
        let running = start(
            env.worker(
                Rig::new(SMALL_BATCHES)
                    .clock(ScaledClock::new(120))
                    .entitlement(gate.clone()),
            ),
        );
        wait_state(&env, id, PARKED).await;
        gate.allow_everything();
        env.wait_cursor(id, 12).await;
        running.stop().await;
        assert_eq!(env.cursor(id).await.state, "active");
        assert_eq!(
            fake.delivered_ids(),
            env.event_ids().await.into_values().collect::<Vec<_>>()
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn resume_moves_only_the_kinds_the_license_covers() {
    bounded(async {
        let env = setup("entitlement_resume_kinds").await;
        let gate = SwitchGate::closed();
        gate.allow(FeatureId::CallbackAzureBlob);
        let mut parked = Vec::new();
        for kind in IntegrationKind::CONTROLLED {
            let id = env
                .add_kind(kind.id(), kind, IntegrationScope::Global, UNREACHABLE)
                .await;
            force_state(&env.pool, id, PARKED, 0).await;
            parked.push((kind, id));
        }
        let moved = resume_entitled(&env.repo(), gate.as_ref(), SystemClock.now())
            .await
            .unwrap();
        assert_eq!(moved, 1);
        for (kind, id) in parked {
            let expected = if kind == IntegrationKind::AzureBlob {
                "active"
            } else {
                PARKED
            };
            assert_eq!(env.cursor(id).await.state, expected, "{}", kind.id());
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deferred_range_is_evicted_beyond_retention_with_gap_and_metric() {
    bounded(async {
        let env = setup("entitlement_retention").await;
        let owner = env.tenant().await;
        let recorder = Arc::new(Recorder::default());
        let id = env
            .add_kind(
                "gcs",
                IntegrationKind::GcsBucket,
                org_scope(&owner),
                UNREACHABLE,
            )
            .await;
        force_state(&env.pool, id, PARKED, 0).await;
        log_aged(&env, 1, 30, 10, Some(&owner)).await;
        log_aged(&env, 31, 40, 0, Some(&owner)).await;

        let lease = elect(&env.pool, SWEEPER, 1).await;
        sweeper(&env, &recorder, limits(ONE_GIB))
            .run_once(&lease)
            .await
            .unwrap();

        let cursor = env.cursor(id).await;
        assert_eq!(cursor.cursor_seq, 30);
        assert_eq!(cursor.state, PARKED, "still unlicensed, still parked");
        assert_eq!(
            gap_rows(&env.pool, id).await,
            [(1, 30, "deferred_evicted".to_owned())]
        );
        let gaps = GapRepo::list(&env.repo(), id).await.unwrap();
        assert_eq!(gaps[0].reason, GapReason::DeferredEvicted);
        assert_eq!(evicted(&recorder), [("gcs_bucket".to_owned(), 30)]);
        let alerts = sqlx::query!(
            r#"SELECT org_id, metadata::text AS "m!" FROM event_outbox
                WHERE kind = 'ops' AND metadata->>'alert_type' = 'license_feature_blocked'"#
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].org_id, Some(to_uuid(owner.org)));
        assert!(alerts[0].m.contains(&id.to_string()));
        assert!(
            !alerts[0].m.contains("127.0.0.1"),
            "no endpoint in the alert"
        );

        sweeper(&env, &recorder, limits(ONE_GIB))
            .run_once(&lease)
            .await
            .unwrap();
        assert_eq!(
            env.cursor(id).await.cursor_seq,
            30,
            "a second pass changes nothing"
        );
        assert_eq!(evicted(&recorder).len(), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deferred_range_is_evicted_beyond_capacity_oldest_first() {
    bounded(async {
        let env = setup("entitlement_capacity").await;
        let recorder = Arc::new(Recorder::default());
        let id = env
            .add_kind(
                "azure",
                IntegrationKind::AzureBlob,
                IntegrationScope::Global,
                UNREACHABLE,
            )
            .await;
        force_state(&env.pool, id, PARKED, 0).await;
        log_aged(&env, 1, 100, 0, None).await;
        let newest_ten = log_bytes(&env.pool, 91, 100).await;

        let lease = elect(&env.pool, SWEEPER, 1).await;
        sweeper(&env, &recorder, limits(newest_ten))
            .run_once(&lease)
            .await
            .unwrap();

        assert_eq!(
            env.cursor(id).await.cursor_seq,
            90,
            "the newest ten fit the budget"
        );
        assert_eq!(
            gap_rows(&env.pool, id).await,
            [(1, 90, "deferred_evicted".to_owned())]
        );
        assert_eq!(evicted(&recorder), [("azure_blob".to_owned(), 90)]);

        sweeper(&env, &recorder, limits(newest_ten))
            .run_once(&lease)
            .await
            .unwrap();
        assert_eq!(
            env.cursor(id).await.cursor_seq,
            90,
            "nothing more than the budget goes"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn other_tenants_events_never_evict_a_tenants_deferred_range() {
    bounded(async {
        let env = setup("entitlement_tenant_capacity").await;
        let (a, b) = (env.tenant().await, env.tenant().await);
        let recorder = Arc::new(Recorder::default());
        let id = env
            .add_kind(
                "gcs",
                IntegrationKind::GcsBucket,
                org_scope(&a),
                UNREACHABLE,
            )
            .await;
        force_state(&env.pool, id, PARKED, 0).await;
        log_aged(&env, 1, 200, 0, Some(&b)).await;
        log_aged(&env, 201, 210, 0, Some(&a)).await;
        let own = log_bytes(&env.pool, 201, 210).await;

        let lease = elect(&env.pool, SWEEPER, 1).await;
        sweeper(&env, &recorder, limits(own))
            .run_once(&lease)
            .await
            .unwrap();

        assert_eq!(
            env.cursor(id).await.cursor_seq,
            0,
            "tenant B's events do not count"
        );
        assert!(gap_rows(&env.pool, id).await.is_empty());
        assert!(evicted(&recorder).is_empty());

        sweeper(&env, &recorder, limits(own - 1))
            .run_once(&lease)
            .await
            .unwrap();
        assert_eq!(
            env.cursor(id).await.cursor_seq,
            201,
            "only tenant A's own oldest event goes, the gap spans B's rows it skips"
        );
        assert_eq!(evicted(&recorder), [("gcs_bucket".to_owned(), 1)]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_sweeper_only_touches_deferred_cursors_and_a_deposed_leader_changes_nothing() {
    bounded(async {
        let env = setup("entitlement_sweeper_scope").await;
        let recorder = Arc::new(Recorder::default());
        let active = env
            .add_kind(
                "active",
                IntegrationKind::GcsBucket,
                IntegrationScope::Global,
                UNREACHABLE,
            )
            .await;
        let parked = env
            .add_kind(
                "parked",
                IntegrationKind::AzureBlob,
                IntegrationScope::Global,
                UNREACHABLE,
            )
            .await;
        force_state(&env.pool, parked, PARKED, 0).await;
        log_aged(&env, 1, 10, 30, None).await;

        let old = elect(&env.pool, SWEEPER, 1).await;
        let current = elect(&env.pool, SWEEPER, 2).await;
        let deposed = sweeper(&env, &recorder, limits(ONE_GIB))
            .run_once(&old)
            .await;
        assert!(matches!(deposed, Err(JobError::Fenced { .. })));
        assert_eq!(env.cursor(parked).await.cursor_seq, 0);

        sweeper(&env, &recorder, limits(ONE_GIB))
            .run_once(&current)
            .await
            .unwrap();
        assert_eq!(env.cursor(parked).await.cursor_seq, 10);
        let untouched = env.cursor(active).await;
        assert_eq!(untouched.cursor_seq, 0);
        assert_eq!(untouched.state, "active");
        assert!(gap_rows(&env.pool, active).await.is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn core_integrations_never_consult_the_gate() {
    bounded(async {
        let env = setup("entitlement_core").await;
        let fake = FakeDestination::start().await.unwrap();
        let gate = SwitchGate::closed();
        let id = env
            .add("generic", IntegrationScope::Global, &fake.endpoint())
            .await;
        env.log_events(1, 25, None, false, false).await;
        let running = start(env.worker(Rig::new(WIDE).entitlement(gate.clone())));
        env.wait_cursor(id, 25).await;
        running.stop().await;

        assert_eq!(
            fake.accepted_ids(),
            env.event_ids().await.into_values().collect::<Vec<_>>()
        );
        assert!(
            gate.calls().is_empty(),
            "the gate was consulted for a core kind"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_delivery_entry_applies_the_gate_to_controlled_kinds_only() {
    bounded(async {
        let env = setup("entitlement_entries").await;
        let fake = FakeDestination::start().await.unwrap();
        let kinds = [
            IntegrationKind::GenericApi,
            IntegrationKind::GcsBucket,
            IntegrationKind::AzureBlob,
            IntegrationKind::GcsPubsub,
        ];
        for kind in kinds {
            for licensed in [false, true] {
                let gate = SwitchGate::closed();
                if licensed {
                    gate.allow_everything();
                }
                let id = env
                    .add_kind(
                        &format!("{}-{licensed}", kind.id()),
                        kind,
                        IntegrationScope::Global,
                        &fake.endpoint(),
                    )
                    .await;
                let seq = 7;
                let entry = DlqEntry {
                    event: parked_event(seq),
                    reason: "rejected by the destination".to_owned(),
                    attempts: 5,
                    parked_at: SystemClock.now(),
                    had_content: false,
                };
                env.repo().push(id, &entry).await.unwrap();
                let worker = env.worker(Rig::new(WIDE).entitlement(gate.clone()));

                let replayed = worker.replay(id, seq).await;
                let label = format!("replay of {} licensed={licensed}", kind.id());
                if kind.feature_of().is_some() && !licensed {
                    assert_eq!(replayed, Err(ReplayError::Unlicensed), "{label}");
                    let kept = DlqRepo::list(&env.repo(), id, 10).await.unwrap();
                    assert_eq!(kept.len(), 1, "{label}: the dead letter stays parked");
                    assert_eq!(
                        kept[0].attempts, 5,
                        "{label}: a refused replay changes nothing"
                    );
                } else {
                    assert!(replayed.is_ok(), "{label}: {replayed:?}");
                }
                let calls = gate.calls();
                assert_eq!(
                    calls.len(),
                    usize::from(kind.feature_of().is_some()),
                    "{label}"
                );
                if let (Some(feature), Some((called, _))) = (kind.feature_of(), calls.first()) {
                    assert_eq!(*called, feature, "{label}");
                }
            }
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_gate_key_is_the_destination_owner_never_event_data() {
    bounded(async {
        let env = setup("entitlement_gate_key").await;
        let owner = env.tenant().await;
        let gate = SwitchGate::closed();
        let tenant_dest = env
            .add_kind(
                "tenant",
                IntegrationKind::GcsBucket,
                org_scope(&owner),
                UNREACHABLE,
            )
            .await;
        let platform_dest = env
            .add_kind(
                "platform",
                IntegrationKind::AzureBlob,
                IntegrationScope::Global,
                UNREACHABLE,
            )
            .await;
        env.log_events(1, 3, Some(&owner), false, false).await;
        let running = start(env.worker(Rig::new(WIDE).entitlement(gate.clone())));
        wait_state(&env, tenant_dest, PARKED).await;
        wait_state(&env, platform_dest, PARKED).await;
        running.stop().await;

        let keys: Vec<String> = gate.calls().into_iter().map(|(_, key)| key).collect();
        let org = OrgId::new(owner.org).to_string();
        assert!(
            keys.iter().all(|key| *key == org || key == "global"),
            "{keys:?}"
        );
        assert!(keys.contains(&org) && keys.iter().any(|key| key == "global"));
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn request_path_and_settlement_ignore_license_state() {
    bounded(async {
        let env = setup("entitlement_l1").await;
        let gate = SwitchGate::closed();
        let id = env
            .add_kind(
                "gcs",
                IntegrationKind::GcsBucket,
                IntegrationScope::Global,
                UNREACHABLE,
            )
            .await;
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata)
             SELECT gen_random_uuid(), 'ops', jsonb_build_object('n', g)
               FROM generate_series(1, 25) AS g"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let lease = elect(&env.pool, JobName("outbox_sequencer"), 1).await;
        let log = PgEventLog::new(&env.pools, Arc::new(SystemClock));
        let outcome = log.sequence_batch(&lease, 100).await.unwrap();
        assert_eq!(
            outcome.moved, 25,
            "events are written whatever the license says"
        );
        assert_eq!(log.watermark().await.unwrap(), 25);
        assert_eq!(log.outbox_depth().await.unwrap(), 0);

        let running = start(env.worker(Rig::new(WIDE).entitlement(gate.clone())));
        wait_state(&env, id, PARKED).await;
        running.stop().await;
        assert_eq!(
            env.cursor(id).await.cursor_seq,
            0,
            "nothing is dropped while parked"
        );
        let readable = log
            .read_range(&RangeQuery {
                scope: IntegrationScope::Global,
                kinds: vec![],
                after_seq: 0,
                up_to_seq: 25,
                limit: 100,
            })
            .await
            .unwrap();
        assert_eq!(
            readable.len(),
            25,
            "the parked destination can still read everything"
        );
        env.close().await;
    })
    .await;
}

#[test]
fn feature_of_maps_every_controlled_kind_to_its_own_feature_and_core_kinds_to_none() {
    let features: Vec<Option<FeatureId>> = IntegrationKind::CONTROLLED
        .into_iter()
        .map(IntegrationKind::feature_of)
        .collect();
    assert_eq!(
        features,
        [
            Some(FeatureId::CallbackGcsBucket),
            Some(FeatureId::CallbackAzureBlob),
            Some(FeatureId::CallbackGcsPubsub)
        ]
    );
    assert_eq!(IntegrationKind::GenericApi.feature_of(), None);
}

#[test]
fn the_sweeper_runs_hourly_on_admin_roles() {
    let sweeper = EntitlementSweeper::new(
        NoEvictions,
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(SystemClock),
        limits(ONE_GIB),
    );
    assert_eq!(sweeper.name(), SWEEPER);
    assert!(
        matches!(sweeper.schedule(), Schedule::Every(every) if every == Duration::from_secs(3600))
    );
    assert!(sweeper.admin_only());
}
