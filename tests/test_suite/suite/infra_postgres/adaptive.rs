//! The adaptive router's persisted cells (design §8.24.4) and the session rollup reads
//! (§8.24.7) on real PostgreSQL: commutative adds across instances, the sample cap, an unknown
//! model, and a rollup that only its own principal can read.

use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{
    ApiKeyId, EventId, InstanceId, ModelGroupId, OrgId, RouterProfileId, TeamId, UserId,
};
use litellm_domain::smart_routing::adaptive::bandit::{COLD_START_MASS, SAMPLE_CAP};
use litellm_domain::smart_routing::adaptive::request_type::RequestType;
use litellm_domain::smart_routing::adaptive::signals::Signals;
use litellm_domain::smart_routing::decision::{Cause, RoutingDecision};
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_domain::smart_routing::rollup::cache_facts;
use litellm_infra_postgres::adaptive::PgAdaptiveStore;
use litellm_infra_postgres::autorouter_baseline::PgAutorouterBaselineStore;
use litellm_infra_postgres::ids::{to_uuid, ts_to_micros};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::smart_insight::PgSmartInsightRepo;
use litellm_infra_postgres::smart_rollups::PgSmartRollupStore;
use litellm_ports::adaptive::{AdaptiveStore, CellDelta, SessionWrite};
use litellm_ports::autorouter_baseline::{AutorouterBaselineStore, NewObservation, RecordOutcome};
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::smart_insight::{RollupPrincipal, SmartInsightRepo};
use litellm_ports::smart_rollups::{RollupTurn, SmartRollupStore, TurnOutcome};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    ids: FixtureIds,
    profile: RouterProfileId,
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
        application_name: "litellm-test-adaptive".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let profile = RouterProfileId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO router_profiles (id, owner_org, name, kind, config) VALUES ($1, NULL, 'adaptive', 'adaptive', $2)",
        to_uuid(profile.ulid()),
        json!({"available_models": ["fast", "strong"]}),
    )
    .execute(&pool)
    .await
    .unwrap();
    for name in ["fast", "strong"] {
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, NULL, $2)",
            to_uuid(Ulid::new()),
            name,
        )
        .execute(&pool)
        .await
        .unwrap();
    }
    Harness {
        _db: db,
        pool,
        pools,
        ids,
        profile,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn delta(&self, model: &str, alpha: f64, beta: f64) -> CellDelta {
        CellDelta {
            profile: self.profile,
            request_type: RequestType::CodeGeneration,
            model: model.to_owned(),
            alpha,
            beta,
        }
    }
}

#[tokio::test]
async fn flushes_of_two_instances_add_up_whatever_their_order() {
    let h = harness("adaptive_commutative").await;
    let first = PgAdaptiveStore::new(&h.pools);
    let second = PgAdaptiveStore::new(&h.pools);
    let a: Vec<CellDelta> = (0..20).map(|_| h.delta("fast", 1.0, 0.0)).collect();
    let b: Vec<CellDelta> = (0..20).map(|_| h.delta("fast", 0.0, 1.0)).collect();
    let (ra, rb) = tokio::join!(first.flush_cells(&a), second.flush_cells(&b));
    assert_eq!(ra.unwrap().applied, 20);
    assert_eq!(rb.unwrap().applied, 20);
    let cells = first.cells(h.profile).await.unwrap();
    let [cell] = cells.as_slice() else {
        panic!("one cell expected: {cells:?}");
    };
    assert_eq!(cell.model, "fast");
    assert_eq!(cell.request_type, RequestType::CodeGeneration);
    assert!((cell.alpha_delta - 20.0).abs() < 1e-9, "{cell:?}");
    assert!((cell.beta_delta - 20.0).abs() < 1e-9, "{cell:?}");
    assert_eq!(cell.total_samples, 40);
    h.close().await;
}

#[tokio::test]
async fn an_update_past_the_sample_cap_is_dropped_and_counted() {
    let h = harness("adaptive_cap").await;
    let store = PgAdaptiveStore::new(&h.pools);
    // The prior mass counts: the cell may take SAMPLE_CAP - COLD_START_MASS of delta in all.
    let room = SAMPLE_CAP - COLD_START_MASS;
    let fill = h.delta("strong", room - 1.0, 0.0);
    assert_eq!(store.flush_cells(&[fill]).await.unwrap().applied, 1);
    let over = [h.delta("strong", 0.0, 2.0), h.delta("strong", 1.0, 0.0)];
    let report = store.flush_cells(&over).await.unwrap();
    assert_eq!(report.dropped_over_cap, 1, "{report:?}");
    assert_eq!(report.applied, 1, "{report:?}");
    let cells = store.cells(h.profile).await.unwrap();
    assert!((cells[0].alpha_delta - room).abs() < 1e-9, "{cells:?}");
    assert!(cells[0].beta_delta.abs() < 1e-9, "{cells:?}");
    h.close().await;
}

#[tokio::test]
async fn an_update_for_a_model_the_profile_cannot_resolve_is_counted_not_stored() {
    let h = harness("adaptive_unknown").await;
    let store = PgAdaptiveStore::new(&h.pools);
    let report = store
        .flush_cells(&[h.delta("deleted-group", 1.0, 0.0)])
        .await
        .unwrap();
    assert_eq!(report.unknown_model, 1);
    assert_eq!(report.applied, 0);
    assert!(store.cells(h.profile).await.unwrap().is_empty());
    h.close().await;
}

#[tokio::test]
async fn session_rollups_are_read_only_under_their_own_principal() {
    let h = harness("adaptive_session_rollup").await;
    let group = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM model_groups WHERE name = 'fast'"#)
        .fetch_one(&h.pool)
        .await
        .unwrap();
    sqlx::query!(
        "INSERT INTO smart_router_session_rollups
           (router_group_id, principal_kind, principal_id, session_hash, org_id, router_type,
            first_turn_at, last_turn_at, last_group, turns)
         VALUES ($1, 'api_key', $2, 'session-1', $3, 'complexity', now(), now(), 'strong', 3)",
        group,
        to_uuid(h.ids.key),
        to_uuid(h.ids.org),
    )
    .execute(&h.pool)
    .await
    .unwrap();
    let repo = PgSmartInsightRepo::new(&h.pools);
    let own = repo
        .session(RollupPrincipal::Key(ApiKeyId::new(h.ids.key)), "session-1")
        .await
        .unwrap()
        .expect("the key's own row");
    assert_eq!(own.turns, 3);
    assert_eq!(own.last_model, "strong");
    let other = repo
        .session(
            RollupPrincipal::Key(ApiKeyId::new(Ulid::new())),
            "session-1",
        )
        .await
        .unwrap();
    assert!(other.is_none(), "another key sees nothing");
    let as_user = repo
        .session(
            RollupPrincipal::User(litellm_domain::ids::UserId::new(h.ids.key)),
            "session-1",
        )
        .await
        .unwrap();
    assert!(as_user.is_none(), "a key's row is not a user's");
    h.close().await;
}

/// The lease of the retention job at epoch 1.
async fn elect(pool: &PgPool) -> LeaderLease {
    const JOB: JobName = JobName("platform_retention");
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, 1)
         ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        JOB.0
    )
    .execute(pool)
    .await
    .unwrap();
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(1),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

fn observation(
    h: &Harness,
    group: ModelGroupId,
    scope: &str,
    request: Ulid,
    at: i64,
) -> NewObservation {
    NewObservation {
        request_id: request,
        scope: scope.to_owned(),
        team: TeamId::new(h.ids.team),
        key: Some(ApiKeyId::new(h.ids.key)),
        router_group: group,
        session_hash: "session-1".to_owned(),
        initial_equivalent: false,
        started_at: jiff::Timestamp::from_second(at).unwrap(),
        data: "digest-and-counts".to_owned(),
    }
}

#[tokio::test]
async fn baseline_observations_raise_the_revision_once_per_request_and_purge_by_age() {
    let h = harness("baseline_observations").await;
    let group = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM model_groups WHERE name = 'fast'"#)
        .fetch_one(&h.pool)
        .await
        .unwrap();
    let group = ModelGroupId::new(Ulid::from(group));
    let store = PgAutorouterBaselineStore::new(&h.pools);
    let scope = "autorouter-baseline:v3:abc";
    let first = Ulid::new();
    let one = observation(&h, group, scope, first, 1_000);
    assert_eq!(
        store.record_observation(&one).await.unwrap(),
        RecordOutcome::Recorded { revision: 1 }
    );
    assert_eq!(
        store.record_observation(&one).await.unwrap(),
        RecordOutcome::Duplicate,
        "a retry changes nothing"
    );
    let two = observation(&h, group, scope, Ulid::new(), 2_000);
    assert_eq!(
        store.record_observation(&two).await.unwrap(),
        RecordOutcome::Recorded { revision: 2 },
        "the retry did not raise the revision"
    );
    let stored = store.observations(scope, 10).await.unwrap();
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].request_id, first, "oldest first");
    assert_eq!(stored[0].data, "digest-and-counts");

    sqlx::query!(
        "UPDATE autorouter_baseline_comparisons SET retired = true WHERE scope = $1",
        scope
    )
    .execute(&h.pool)
    .await
    .unwrap();
    let late = observation(&h, group, scope, Ulid::new(), 3_000);
    assert_eq!(
        store.record_observation(&late).await.unwrap(),
        RecordOutcome::Retired
    );

    let lease = elect(&h.pool).await;
    let purged = store
        .purge_before(&lease, jiff::Timestamp::from_second(1_500).unwrap())
        .await
        .unwrap();
    assert_eq!(purged.observations, 1);
    assert_eq!(
        purged.comparisons, 0,
        "an observation is left, the comparison stays"
    );
    h.close().await;
}

struct Turn {
    event: EventId,
    at: Timestamp,
}

/// A settled user event of a routed request: the `spend_events` row the rollup store reads the
/// decision and the saving from, and the turn the usage event carries.
async fn routed_turn(
    h: &Harness,
    router: ModelGroupId,
    served: ModelGroupId,
    at_second: i64,
    cost: &str,
    saved: &str,
) -> (Turn, RollupTurn) {
    let at = Timestamp::from_second(at_second).unwrap();
    let event = EventId::new(Ulid::new());
    let decision = serde_json::to_value(RoutingDecision {
        router_group_id: router,
        router_type: RouterKind::Adaptive,
        profile_version: 1,
        cause: Cause::Bandit,
        tier: Some("strong".to_owned()),
        classifier_model: None,
        classifier_cost: None,
        savings_baseline_model: None,
        savings_baseline_deployment_id: None,
        classifier_failure: None,
    })
    .unwrap();
    sqlx::query!(
        "INSERT INTO spend_events
           (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot, role,
            origin, org_id, team_id, resource_kind, resource_id, charge_policy, status,
            catalog_version_id, overrides_revision, cost, price_missing, detail, cost_breakdown,
            routing_decision, saved_spend)
         VALUES (timestamptz 'epoch' + $1::bigint * interval '1 microsecond', $2, gen_random_uuid(),
                 gen_random_uuid(), 0, 0, 0, 'primary', 'user', $3, $4, 'model_group',
                 gen_random_uuid(), 'billable', 'settled', gen_random_uuid(), 0,
                 $5::text::numeric, false, '{}'::jsonb, '{}'::jsonb, $6, $7::text::numeric)",
        ts_to_micros(at),
        to_uuid(event.ulid()),
        to_uuid(h.ids.org),
        to_uuid(h.ids.team),
        cost,
        decision,
        saved,
    )
    .execute(&h.pool)
    .await
    .unwrap();
    let turn = RollupTurn {
        event_id: event,
        event_at: at,
        org: OrgId::new(h.ids.org),
        key: Some(ApiKeyId::new(h.ids.key)),
        user: Some(UserId::new(Ulid::new())),
        session: Some("session-1".to_owned()),
        served_group: served,
        cache: cache_facts(true, 100, 0, 0, 0),
        total_tokens: 150,
        cost: cost.parse().unwrap(),
    };
    (Turn { event, at }, turn)
}

#[tokio::test]
async fn a_routed_turn_folds_into_the_session_and_daily_rollups_once() {
    let h = harness("smart_rollup_fold").await;
    let served = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM model_groups WHERE name = 'fast'"#)
        .fetch_one(&h.pool)
        .await
        .unwrap();
    let served = ModelGroupId::new(Ulid::from(served));
    let router = ModelGroupId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name, kind, router_profile_id)
         VALUES ($1, NULL, 'auto', 'smart_router', $2)",
        to_uuid(router.ulid()),
        to_uuid(h.profile.ulid()),
    )
    .execute(&h.pool)
    .await
    .unwrap();
    let store = PgSmartRollupStore::new(&h.pools);

    let (first, mut turn_one) =
        routed_turn(&h, router, served, 1_700_000_000, "0.25", "0.75").await;
    assert_eq!(
        store.apply_turn(&turn_one).await.unwrap(),
        TurnOutcome::Applied
    );
    assert_eq!(
        store.apply_turn(&turn_one).await.unwrap(),
        TurnOutcome::Duplicate,
        "a redelivered event folds once"
    );
    let user = turn_one.user;
    let (second, mut turn_two) = routed_turn(&h, router, served, 1_700_000_060, "0.5", "1.5").await;
    turn_two.user = user;
    assert_eq!(
        store.apply_turn(&turn_two).await.unwrap(),
        TurnOutcome::Applied
    );
    turn_one.event_id = EventId::new(Ulid::new());
    assert_eq!(
        store.apply_turn(&turn_one).await.unwrap(),
        TurnOutcome::NotRouted,
        "an event with no settled routed row is not a turn"
    );
    assert!(first.at < second.at && first.event != second.event);

    let rows = sqlx::query!(
        r#"SELECT principal_kind, turns, covered_turns, cache_hits, total_tokens,
                  cost AS "cost!: rust_decimal::Decimal", saved_cost AS "saved!: rust_decimal::Decimal",
                  last_group
           FROM smart_router_session_rollups ORDER BY principal_kind"#
    )
    .fetch_all(&h.pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 2, "one row per principal: key and user");
    for row in &rows {
        assert_eq!(row.turns, 2, "{}", row.principal_kind);
        assert_eq!(row.covered_turns, 2);
        assert_eq!(row.cache_hits, 2);
        assert_eq!(row.total_tokens, 300);
        assert_eq!(row.cost, "0.75".parse().unwrap());
        assert_eq!(row.saved, "2.25".parse().unwrap());
        assert_eq!(row.last_group, "fast");
    }
    let daily = sqlx::query!(
        r#"SELECT turns, cost AS "cost!: rust_decimal::Decimal" FROM smart_router_daily_rollups"#
    )
    .fetch_all(&h.pool)
    .await
    .unwrap();
    assert_eq!(daily.len(), 1, "both turns fall on one UTC day of one key");
    assert_eq!(daily[0].turns, 2);
    assert_eq!(daily[0].cost, "0.75".parse().unwrap());
    h.close().await;
}

fn session_write(
    h: &Harness,
    model: &str,
    turn: u32,
    turns: u32,
    signals: Signals,
) -> SessionWrite {
    SessionWrite {
        profile: h.profile,
        org: OrgId::new(h.ids.org),
        session_hash: "session-1".to_owned(),
        model: model.to_owned(),
        request_type: RequestType::Writing,
        signals,
        turns,
        turn,
        clean_credit_awarded: false,
        terminal_status: None,
    }
}

#[tokio::test]
async fn session_snapshots_add_per_model_and_keep_the_last_turn_credit_and_status() {
    let h = harness("adaptive_session_snapshot").await;
    let store = PgAdaptiveStore::new(&h.pools);
    let disengaged = Signals {
        disengagement: 1,
        ..Signals::default()
    };
    let satisfied = Signals {
        satisfaction: 1,
        ..Signals::default()
    };

    assert!(
        store
            .record_session(&session_write(&h, "fast", 1, 1, Signals::default()))
            .await
            .unwrap()
    );
    store
        .record_session(&session_write(&h, "fast", 2, 0, disengaged))
        .await
        .unwrap();
    store
        .record_session(&session_write(&h, "strong", 2, 1, disengaged))
        .await
        .unwrap();
    let mut credited = session_write(&h, "fast", 3, 1, satisfied);
    credited.clean_credit_awarded = true;
    store.record_session(&credited).await.unwrap();
    let mut failed = session_write(
        &h,
        "fast",
        0,
        0,
        Signals {
            exhaustion: 1,
            ..Signals::default()
        },
    );
    failed.terminal_status = Some(503);
    store.record_session(&failed).await.unwrap();

    let row = sqlx::query!(
        r#"SELECT s.turn_count, s.disengagement_count, s.satisfaction_count, s.exhaustion_count,
                  s.last_processed_turn, s.clean_credit_awarded, s.terminal_status, s.classified_type
           FROM adaptive_router_sessions s JOIN model_groups mg ON mg.id = s.model_group_id
           WHERE mg.name = 'fast'"#
    )
    .fetch_one(&h.pool)
    .await
    .unwrap();
    assert_eq!(row.turn_count, 2);
    assert_eq!(row.disengagement_count, 1);
    assert_eq!(row.satisfaction_count, 1);
    assert_eq!(row.exhaustion_count, 1);
    assert_eq!(
        row.last_processed_turn, 3,
        "a failure write never lowers the turn"
    );
    assert!(row.clean_credit_awarded);
    assert_eq!(row.terminal_status, Some(503));
    assert_eq!(row.classified_type, "writing");
    let totals = store.session_totals(h.profile).await.unwrap();
    assert_eq!(totals.len(), 2, "one row per model: {totals:?}");
    h.close().await;
}

#[tokio::test]
async fn a_session_snapshot_for_a_model_the_profile_cannot_resolve_is_not_written() {
    let h = harness("adaptive_session_unknown").await;
    let store = PgAdaptiveStore::new(&h.pools);

    let written = store
        .record_session(&session_write(
            &h,
            "deleted-group",
            1,
            1,
            Signals::default(),
        ))
        .await
        .unwrap();

    assert!(!written);
    assert!(store.session_totals(h.profile).await.unwrap().is_empty());
    h.close().await;
}
