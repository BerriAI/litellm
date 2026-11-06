use std::time::Duration;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{DeploymentId, InstanceId, ModelGroupId, OrgId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::{ensure_org_scope, read_all};
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::models::{DiscoveryError, DiscoveryRepo};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use super::bounded;

const JOB: JobName = JobName("model_discovery");

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgDiscoveryRepo,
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
        application_name: "litellm-test-discovery".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let repo = PgDiscoveryRepo::new(&pools);
    Harness {
        _db: db,
        pool,
        pools,
        repo,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    /// A wildcard deployment to record models for.
    async fn deployment(&self, name: &str) -> DeploymentId {
        let group = ModelFixture::group(
            &self.pool,
            None,
            name,
            ModelGroupKind::Wildcard,
            &GroupPolicy {
                wildcard: Some(Default::default()),
                ..GroupPolicy::default()
            },
        )
        .await
        .unwrap();
        ModelFixture::deployment(
            &self.pool,
            group,
            "ollama",
            &Endpoint::Url {
                base_url: Url::parse("http://127.0.0.1:11434").unwrap(),
            },
            "{capture}",
            &DeploymentParams::default(),
        )
        .await
        .unwrap()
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

    async fn seen(&self, d: DeploymentId, model: &str) -> (i64, i64) {
        let r = sqlx::query!(
            r#"SELECT (extract(epoch from first_seen_at) * 1000000)::bigint AS "first!",
                      (extract(epoch from last_seen_at) * 1000000)::bigint AS "last!"
               FROM discovered_models WHERE deployment_id = $1 AND model_id = $2"#,
            to_uuid(d.ulid()),
            model
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (r.first, r.last)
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

fn names(models: &[&str]) -> Vec<String> {
    models.iter().map(|m| (*m).to_owned()).collect()
}

#[tokio::test]
async fn record_then_discovered_roundtrip() {
    bounded(async {
        let h = harness("discovery_roundtrip").await;
        let a = h.deployment("openai/*").await;
        let b = h.deployment("ollama/*").await;
        let leader = h.elect(3).await;

        h.repo
            .record(&leader, a, &names(&["llama3", "gpt-oss", "llama3"]))
            .await
            .unwrap();
        h.repo.record(&leader, b, &names(&["qwen3"])).await.unwrap();
        let (first, last) = h.seen(a, "llama3").await;
        assert_eq!(first, last);

        tokio::time::sleep(Duration::from_millis(5)).await;
        h.repo
            .record(&leader, a, &names(&["llama3", "phi4"]))
            .await
            .unwrap();
        let (first_again, last_again) = h.seen(a, "llama3").await;
        assert_eq!(first_again, first, "first_seen_at is kept");
        assert!(last_again > last, "last_seen_at advances");

        let found = h.repo.discovered(&[a]).await.unwrap();
        let listed: Vec<(DeploymentId, &str)> = found
            .iter()
            .map(|m| (m.deployment, m.model_id.as_str()))
            .collect();
        assert_eq!(listed, [(a, "gpt-oss"), (a, "llama3"), (a, "phi4")]);
        let llama = found.iter().find(|m| m.model_id == "llama3").unwrap();
        assert_eq!(llama.last_seen_at.as_microsecond(), last_again);

        let both = h.repo.discovered(&[a, b]).await.unwrap();
        assert_eq!(both.len(), 4);
        assert!(h.repo.discovered(&[]).await.unwrap().is_empty());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn record_with_a_stale_epoch_is_fenced() {
    bounded(async {
        let h = harness("discovery_fenced").await;
        let d = h.deployment("openai/*").await;
        let deposed = h.elect(1).await;
        h.elect(2).await;

        let err = h
            .repo
            .record(&deposed, d, &names(&["llama3"]))
            .await
            .unwrap_err();
        assert_eq!(
            err,
            DiscoveryError::Fenced {
                mine: LeaderEpoch(1),
                current: LeaderEpoch(2)
            }
        );
        assert!(h.repo.discovered(&[d]).await.unwrap().is_empty());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn new_models_bump_the_owner_revision() {
    bounded(async {
        let h = harness("discovery_revision").await;
        let global = h.deployment("openai/*").await;
        let org = OrgId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, 'disco')",
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        {
            let mut conn = h.pool.acquire().await.unwrap();
            ensure_org_scope(&mut conn, org).await.unwrap();
        }
        let group = ModelFixture::group(
            &h.pool,
            Some(org),
            "private/*",
            ModelGroupKind::Wildcard,
            &GroupPolicy {
                wildcard: Some(Default::default()),
                ..GroupPolicy::default()
            },
        )
        .await
        .unwrap();
        let private = ModelFixture::deployment(
            &h.pool,
            group,
            "openai",
            &Endpoint::Url {
                base_url: Url::parse("https://api.example.com").unwrap(),
            },
            "{capture}",
            &DeploymentParams::default(),
        )
        .await
        .unwrap();
        let leader = h.elect(1).await;
        let revisions = || async {
            let mut conn = h.pool.acquire().await.unwrap();
            read_all(&mut conn).await.unwrap()
        };
        let before = revisions().await;

        h.repo
            .record(&leader, global, &names(&["a"]))
            .await
            .unwrap();
        let after_new = revisions().await;
        assert_eq!(after_new.global, before.global + 1);
        assert_eq!(after_new.orgs, before.orgs);

        h.repo
            .record(&leader, global, &names(&["a"]))
            .await
            .unwrap();
        assert_eq!(
            revisions().await,
            after_new,
            "a re-seen model changes no revision"
        );

        h.repo
            .record(&leader, private, &names(&["x", "y"]))
            .await
            .unwrap();
        let after_org = revisions().await;
        assert_eq!(after_org.global, after_new.global);
        assert_eq!(after_org.orgs[&org], after_new.orgs[&org] + 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn fixture_deployment_of_a_missing_group_fails() {
    bounded(async {
        let h = harness("discovery_fixture_missing_group").await;
        let missing = ModelFixture::deployment(
            &h.pool,
            ModelGroupId::new(Ulid::new()),
            "openai",
            &Endpoint::Url {
                base_url: Url::parse("https://api.example.com").unwrap(),
            },
            "m",
            &DeploymentParams::default(),
        )
        .await;
        assert!(missing.is_err());
        h.close().await;
    })
    .await;
}
