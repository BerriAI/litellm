//! The adaptive router's persisted cells (design §8.24.4) and the session rollup reads
//! (§8.24.7) on real PostgreSQL: commutative adds across instances, the sample cap, an unknown
//! model, and a rollup that only its own principal can read.

use std::time::Duration;

use litellm_domain::ids::{ApiKeyId, ModelGroupId, RouterProfileId, TeamId};
use litellm_domain::smart_routing::adaptive::bandit::{COLD_START_MASS, SAMPLE_CAP};
use litellm_domain::smart_routing::adaptive::request_type::RequestType;
use litellm_infra_postgres::adaptive::PgAdaptiveStore;
use litellm_infra_postgres::autorouter_baseline::PgAutorouterBaselineStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::smart_insight::PgSmartInsightRepo;
use litellm_ports::adaptive::{AdaptiveStore, CellDelta};
use litellm_ports::autorouter_baseline::{
    AutorouterBaselineStore, NewObservation, RecordOutcome,
};
use litellm_ports::smart_insight::{RollupPrincipal, SmartInsightRepo};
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
        .session(RollupPrincipal::Key(ApiKeyId::new(Ulid::new())), "session-1")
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

fn observation(h: &Harness, group: ModelGroupId, scope: &str, request: Ulid, at: i64) -> NewObservation {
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

    sqlx::query!("UPDATE autorouter_baseline_comparisons SET retired = true WHERE scope = $1", scope)
        .execute(&h.pool)
        .await
        .unwrap();
    let late = observation(&h, group, scope, Ulid::new(), 3_000);
    assert_eq!(
        store.record_observation(&late).await.unwrap(),
        RecordOutcome::Retired
    );

    let purged = store
        .purge_before(jiff::Timestamp::from_second(1_500).unwrap())
        .await
        .unwrap();
    assert_eq!(purged.observations, 1);
    assert_eq!(purged.comparisons, 0, "an observation is left, the comparison stays");
    h.close().await;
}
