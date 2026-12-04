//! The runtime store of the shadow evaluation jobs (design §8.24.7) on real PostgreSQL: which legs
//! may sample, the append-only attempts (one per arm), the commutative funnel adds and the close of
//! the legs that ended, which a deposed leader cannot do.

use std::time::Duration;

use litellm_domain::ids::{InstanceId, ModelGroupId, ShadowEvalJobId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::shadow_evals::PgShadowEvalRunRepo;
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::shadow_evals::{
    AttemptOutcome, LegFunnel, NewAttempt, ShadowEvalRunRepo, ShadowEvalStoreError,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use ulid::Ulid;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    ids: FixtureIds,
    router: ModelGroupId,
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
        application_name: "litellm-test-shadow-eval-runs".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let router = Ulid::new();
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, NULL, 'smart')",
        to_uuid(router),
    )
    .execute(&pool)
    .await
    .unwrap();
    Harness {
        _db: db,
        pool,
        pools,
        ids,
        router: ModelGroupId::new(router),
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    /// A forward leg for a target of its own (a target has one active leg), ending in
    /// `ends_in_seconds` seconds (negative:
    /// already over), with a hard budget account holding `settled` of 10.
    async fn leg(&self, ends_in_seconds: i64, settled: i64, max_turns: i32) -> ShadowEvalJobId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO shadow_eval_jobs
               (id, group_id, target_type, target_id, router_group_ids, direction, judge_model,
                shadow_percentage, max_turns, max_budget, ends_at)
             VALUES ($1, $1, 'team', $2, ARRAY[$3]::uuid[], 'forward', 'judge', 50, $4, 10,
                     now() + $5::bigint * interval '1 second')",
            to_uuid(id),
            to_uuid(Ulid::new()),
            to_uuid(self.router.ulid()),
            max_turns,
            ends_in_seconds,
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO shadow_eval_funnel (job_id) VALUES ($1)",
            to_uuid(id)
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO budget_accounts
               (id, scope_kind, scope_id, period_type, period_start, hard_limit, settled, policy_version)
             VALUES ($1, 'shadow_eval_job', $2, 'total', DATE '1970-01-01', 10, $3, 1)",
            to_uuid(Ulid::new()),
            id.to_string(),
            Decimal::from(settled),
        )
        .execute(&self.pool)
        .await
        .unwrap();
        ShadowEvalJobId::new(id)
    }

    fn attempt(&self, leg: ShadowEvalJobId, request: Ulid) -> NewAttempt {
        NewAttempt {
            leg,
            request,
            router: self.router,
            outcome: AttemptOutcome::Shadow,
            tier: Some("simple".to_owned()),
            real_model: Some("strong".to_owned()),
            shadow_model: Some("fast".to_owned()),
            confidence: Some(0.8),
            judge_cost: Decimal::new(1, 2),
            shadow_cost: Decimal::new(2, 2),
            real_cost: Some(Decimal::new(3, 2)),
            real_classifier_cost: None,
            shadow_classifier_cost: None,
            real_cache_hit: false,
            error: None,
        }
    }
}

fn lease(epoch: u64) -> LeaderLease {
    LeaderLease {
        job: JobName("shadow_eval_close"),
        epoch: LeaderEpoch(epoch),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

async fn elect(pool: &PgPool, epoch: i64) {
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ('shadow_eval_close', $1)
         ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        epoch
    )
    .execute(pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn only_running_legs_under_their_attempt_valve_may_sample() {
    let h = harness("shadow_runs_active").await;
    let repo = PgShadowEvalRunRepo::new(&h.pools);
    let running = h.leg(3600, 0, 10_000).await;
    let over = h.leg(-5, 0, 10_000).await;
    let valve = h.leg(3600, 0, 1).await;
    repo.record_attempt(&h.attempt(valve, Ulid::new()))
        .await
        .unwrap();
    let stopped = h.leg(3600, 0, 10_000).await;
    sqlx::query!(
        "UPDATE shadow_eval_jobs SET stopped_at = now() WHERE id = $1",
        to_uuid(stopped.ulid())
    )
    .execute(&h.pool)
    .await
    .unwrap();
    let ids: Vec<ShadowEvalJobId> = repo
        .active_legs()
        .await
        .unwrap()
        .into_iter()
        .map(|leg| leg.id)
        .collect();
    assert_eq!(
        ids,
        vec![running],
        "over {over}, valve {valve}, stopped {stopped}"
    );
    h.close().await;
}

#[tokio::test]
async fn an_arm_has_one_attempt_and_a_repeat_writes_nothing() {
    let h = harness("shadow_runs_attempt").await;
    let repo = PgShadowEvalRunRepo::new(&h.pools);
    let leg = h.leg(3600, 0, 10_000).await;
    let request = Ulid::new();
    assert!(!repo.attempt_recorded(leg, request, h.router).await.unwrap());
    assert!(repo.record_attempt(&h.attempt(leg, request)).await.unwrap());
    assert!(repo.attempt_recorded(leg, request, h.router).await.unwrap());
    let mut again = h.attempt(leg, request);
    again.outcome = AttemptOutcome::Real;
    assert!(!repo.record_attempt(&again).await.unwrap());
    let outcome = sqlx::query_scalar!(
        r#"SELECT outcome AS "outcome!" FROM shadow_eval_attempts WHERE job_id = $1"#,
        to_uuid(leg.ulid())
    )
    .fetch_one(&h.pool)
    .await
    .unwrap();
    assert_eq!(outcome, "shadow");
    h.close().await;
}

#[tokio::test]
async fn funnel_adds_of_two_instances_accumulate() {
    let h = harness("shadow_runs_funnel").await;
    let first = PgShadowEvalRunRepo::new(&h.pools);
    let second = PgShadowEvalRunRepo::new(&h.pools);
    let leg = h.leg(3600, 0, 10_000).await;
    let delta = LegFunnel {
        not_sampled: 5,
        unjudgeable: 1,
        shed: 2,
        withheld: 3,
    };
    let first_deltas = [(leg, delta.clone())];
    let second_deltas = [(leg, delta)];
    let (a, b) = tokio::join!(
        first.add_funnel(&first_deltas),
        second.add_funnel(&second_deltas)
    );
    a.unwrap();
    b.unwrap();
    let row = sqlx::query!(
        r#"SELECT not_sampled AS "not_sampled!", unjudgeable AS "unjudgeable!", shed AS "shed!",
                  withheld AS "withheld!" FROM shadow_eval_funnel WHERE job_id = $1"#,
        to_uuid(leg.ulid())
    )
    .fetch_one(&h.pool)
    .await
    .unwrap();
    assert_eq!(
        (row.not_sampled, row.unjudgeable, row.shed, row.withheld),
        (10, 2, 4, 6)
    );
    h.close().await;
}

#[tokio::test]
async fn close_stops_ended_and_budget_exhausted_legs_once_and_a_deposed_leader_closes_nothing() {
    let h = harness("shadow_runs_close").await;
    let repo = PgShadowEvalRunRepo::new(&h.pools);
    let running = h.leg(3600, 4, 10_000).await;
    let over = h.leg(-5, 0, 10_000).await;
    let spent = h.leg(3600, 10, 10_000).await;
    elect(&h.pool, 2).await;
    let deposed = repo.close_due(&lease(1)).await.unwrap_err();
    assert!(
        matches!(deposed, ShadowEvalStoreError::Fenced { .. }),
        "{deposed:?}"
    );
    let mut closed = repo.close_due(&lease(2)).await.unwrap();
    closed.sort();
    let mut expected = vec![over, spent];
    expected.sort();
    assert_eq!(closed, expected, "running {running} must stay open");
    assert!(repo.close_due(&lease(2)).await.unwrap().is_empty());
    h.close().await;
}

#[tokio::test]
async fn a_key_reads_its_own_model_list_and_a_missing_or_deleted_key_reads_nothing() {
    let h = harness("shadow_runs_key_models").await;
    let repo = PgShadowEvalRunRepo::new(&h.pools);
    sqlx::query!(
        "UPDATE api_keys SET allowed_models = ARRAY['router-a'] WHERE id = $1",
        to_uuid(h.ids.key)
    )
    .execute(&h.pool)
    .await
    .unwrap();
    let key = litellm_domain::ids::ApiKeyId::new(h.ids.key);
    assert_eq!(
        repo.key_allowed_models(key).await.unwrap(),
        Some(vec!["router-a".to_owned()])
    );
    let unknown = litellm_domain::ids::ApiKeyId::new(Ulid::new());
    assert_eq!(repo.key_allowed_models(unknown).await.unwrap(), None);
    sqlx::query!(
        "UPDATE api_keys SET deleted_at = now() WHERE id = $1",
        to_uuid(h.ids.key)
    )
    .execute(&h.pool)
    .await
    .unwrap();
    assert_eq!(repo.key_allowed_models(key).await.unwrap(), None);
    h.close().await;
}
