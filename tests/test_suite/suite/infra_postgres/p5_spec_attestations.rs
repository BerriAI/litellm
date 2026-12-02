//! Attestations of appended provider specs (plan P5 Task 12 b, design §7.4.6).

use std::time::Duration;

use litellm_domain::ids::{DeploymentId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{KnownIds, Trust};
use litellm_infra_providers_compat::spec_loader::{LoadedSpecs, load};
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::spec_attestation::{
    AttestationError, NewAttestation, SpecAttestationRepo, SpecDependents,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

use crate::support::bounded;

const SPEC: &str = r#"
schema_version = 1
id = "acme_ai"
family = "compat_config"
trust = "attested"

[endpoint]
base_url = "https://api.acme.test/v1"

[auth]
kind = "header"
header = "Authorization"
format = "Bearer {key}"

[protocols.chat]
stream = true
stream_usage = "stream_options"

[params.chat]
output_cap = "max_tokens"
supported = ["max_tokens", "stream", "stream_options"]

[usage]
source = "upstream"
mapping = "openai_chat"

[settlement]
proven_zero = [400]

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"
"#;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgSpecAttestationRepo,
    user: UserId,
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
        application_name: "litellm-test-attestations".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, $2)",
        to_uuid(id),
        format!("{id}@example.test")
    )
    .execute(&pool)
    .await
    .unwrap();
    Harness {
        _db: db,
        repo: PgSpecAttestationRepo::new(&pools),
        pool,
        pools,
        user: UserId::new(id),
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn elect(&self, epoch: i64) -> LeaderLease {
        const JOB: JobName = JobName("provider_spec_review");
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
            JOB.0,
            epoch
        )
        .execute(&self.pool)
        .await
        .unwrap();
        LeaderLease {
            job: JOB,
            epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
            instance: litellm_domain::ids::InstanceId::new(Ulid::new()),
            last_started: None,
        }
    }

    async fn deployment(&self, state: &str) -> DeploymentId {
        let group = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO model_groups (id, name) VALUES ($1, $2)",
            group,
            format!("group-{group}")
        )
        .execute(&self.pool)
        .await
        .unwrap();
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model, admin_state) \
             VALUES ($1, $2, 'acme_ai', $3, 'm', $4)",
            to_uuid(id),
            group,
            serde_json::json!({}),
            state
        )
        .execute(&self.pool)
        .await
        .unwrap();
        DeploymentId::new(id)
    }

    async fn global_revision(&self) -> i64 {
        sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn admin_state(&self, id: DeploymentId) -> (String, i64) {
        let row = sqlx::query!(
            "SELECT admin_state, version FROM deployments WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (row.admin_state, row.version)
    }

    fn evidence() -> serde_json::Value {
        serde_json::json!([{
            "url": "https://docs.acme.test/billing",
            "checked_on": "2026-11-10",
            "quote": "output is capped at max_tokens"
        }])
    }

    async fn attest(&self, spec_id: &str, hash: [u8; 32]) -> Result<(), AttestationError> {
        self.repo
            .attest(NewAttestation {
                spec_id: spec_id.to_owned(),
                spec_hash: hash,
                attested_by: self.user,
                contract_evidence: Harness::evidence(),
            })
            .await
    }

    async fn audit_actions(&self) -> Vec<String> {
        sqlx::query_scalar!("SELECT action FROM audit_log ORDER BY at, id")
            .fetch_all(&self.pool)
            .await
            .unwrap()
    }
}

async fn served_trust(h: &Harness, dir: &std::path::Path) -> Trust {
    let attested = h.repo.attested_hashes().await.unwrap();
    let (served, report) = load(
        &[dir.to_path_buf()],
        &KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
        &|id: &str, hash: &[u8; 32]| attested.contains(&(id.to_owned(), *hash)),
        &LoadedSpecs::default(),
    );
    assert!(report.rejected.is_empty(), "{:?}", report.rejected);
    served.get("acme_ai").unwrap().spec().trust
}

fn spec_hash(dir: &std::path::Path) -> [u8; 32] {
    let (served, _) = load(
        &[dir.to_path_buf()],
        &KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
        &|_: &str, _: &[u8; 32]| true,
        &LoadedSpecs::default(),
    );
    served.get("acme_ai").unwrap().hash()
}

#[tokio::test]
async fn attestation_binds_to_the_exact_spec_hash() {
    bounded(async {
        let h = harness("p5_attest_binds").await;
        let hash = [7u8; 32];
        h.attest("acme_ai", hash).await.unwrap();
        assert!(h.repo.is_attested("acme_ai", &hash).await.unwrap());
        assert!(!h.repo.is_attested("acme_ai", &[8u8; 32]).await.unwrap());
        assert!(!h.repo.is_attested("other_ai", &hash).await.unwrap());
        assert_eq!(h.audit_actions().await, ["provider_spec.attested"]);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn editing_an_attested_spec_drops_the_attestation() {
    bounded(async {
        let h = harness("p5_attest_edit").await;
        let dir = litellm_test_suite::dist_dir("p5_attest_edit_files").unwrap();
        std::fs::write(dir.join("acme.toml"), SPEC).unwrap();
        assert_eq!(served_trust(&h, &dir).await, Trust::Unverified);

        h.attest("acme_ai", spec_hash(&dir)).await.unwrap();
        assert_eq!(served_trust(&h, &dir).await, Trust::Attested);

        std::fs::write(
            dir.join("acme.toml"),
            SPEC.replace("proven_zero = [400]", "proven_zero = [400, 401]"),
        )
        .unwrap();
        assert_eq!(served_trust(&h, &dir).await, Trust::Unverified);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_attestation_needs_evidence_and_an_existing_user() {
    bounded(async {
        let h = harness("p5_attest_refusals").await;
        for evidence in [
            serde_json::json!([]),
            serde_json::json!({}),
            serde_json::json!(["text"]),
        ] {
            let refused = h
                .repo
                .attest(NewAttestation {
                    spec_id: "acme_ai".to_owned(),
                    spec_hash: [1u8; 32],
                    attested_by: h.user,
                    contract_evidence: evidence,
                })
                .await;
            assert_eq!(refused, Err(AttestationError::EvidenceMissing));
        }
        let stranger = h
            .repo
            .attest(NewAttestation {
                spec_id: "acme_ai".to_owned(),
                spec_hash: [1u8; 32],
                attested_by: UserId::new(Ulid::new()),
                contract_evidence: Harness::evidence(),
            })
            .await;
        assert_eq!(stranger, Err(AttestationError::UnknownUser));
        assert!(!h.repo.is_attested("acme_ai", &[1u8; 32]).await.unwrap());
        assert!(h.audit_actions().await.is_empty());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_flagged_attestation_stops_counting_until_attested_again() {
    bounded(async {
        let h = harness("p5_attest_flag").await;
        let hash = [3u8; 32];
        let deployment = DeploymentId::new(Ulid::new());
        let lease = h.elect(1).await;
        assert!(
            !h.repo
                .flag_breach(&lease, "acme_ai", &hash, deployment)
                .await
                .unwrap()
        );
        h.attest("acme_ai", hash).await.unwrap();
        assert!(
            h.repo
                .flag_breach(&lease, "acme_ai", &hash, deployment)
                .await
                .unwrap()
        );
        assert!(
            !h.repo
                .flag_breach(&lease, "acme_ai", &hash, deployment)
                .await
                .unwrap()
        );
        assert!(!h.repo.is_attested("acme_ai", &hash).await.unwrap());
        assert!(h.repo.attested_hashes().await.unwrap().is_empty());

        h.attest("acme_ai", hash).await.unwrap();
        assert!(h.repo.is_attested("acme_ai", &hash).await.unwrap());
        assert_eq!(
            h.audit_actions().await,
            [
                "provider_spec.attested",
                "provider_spec.breach_flagged",
                "provider_spec.attested"
            ]
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stale_lease_flags_nothing_and_disables_nothing() {
    bounded(async {
        let h = harness("p5_attest_fenced").await;
        let hash = [4u8; 32];
        let deployment = h.deployment("enabled").await;
        h.attest("acme_ai", hash).await.unwrap();
        let stale = h.elect(1).await;
        let _current = h.elect(2).await;

        let flagged = h
            .repo
            .flag_breach(&stale, "acme_ai", &hash, deployment)
            .await;
        assert!(
            matches!(flagged, Err(AttestationError::Fenced { .. })),
            "{flagged:?}"
        );
        assert!(h.repo.is_attested("acme_ai", &hash).await.unwrap());

        let disabled = h.repo.disable(&stale, &[deployment]).await;
        assert!(
            matches!(disabled, Err(AttestationError::Fenced { .. })),
            "{disabled:?}"
        );
        assert_eq!(h.admin_state(deployment).await.0, "enabled");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn disabling_dependents_changes_only_enabled_deployments_and_audits_each() {
    bounded(async {
        let h = harness("p5_attest_disable").await;
        let lease = h.elect(1).await;
        let on = h.deployment("enabled").await;
        let off = h.deployment("disabled").await;
        let untouched = h.deployment("enabled").await;
        let (_, version) = h.admin_state(on).await;
        let revision = h.global_revision().await;

        let changed = h.repo.disable(&lease, &[on, off]).await.unwrap();
        assert_eq!(changed, [on]);
        assert_eq!(
            h.admin_state(on).await,
            ("disabled".to_owned(), version + 1)
        );
        assert_eq!(h.admin_state(off).await.0, "disabled");
        assert_eq!(h.admin_state(untouched).await.0, "enabled");
        assert_eq!(h.audit_actions().await, ["deployment.disable"]);

        assert_eq!(
            h.global_revision().await,
            revision + 1,
            "one bump for the scope, however many rows"
        );
        let again = h.repo.disable(&lease, &[on]).await.unwrap();
        assert!(again.is_empty());
        assert_eq!(
            h.global_revision().await,
            revision + 1,
            "nothing changed, nothing bumped"
        );
        assert_eq!(h.audit_actions().await, ["deployment.disable"]);
        h.close().await;
    })
    .await;
}
