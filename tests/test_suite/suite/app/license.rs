//! License import, evaluation and gating (plan Task 13; design §8.17.4–§8.17.8, §8.17.15; D5, D45).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::body::to_bytes;
use axum::response::IntoResponse;
use base64::Engine;
use jiff::{SignedDuration, Timestamp};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::error::status_and_code;
use litellm_api_http::ops::router as ops_router;
use litellm_app::admin::keys::OwnerRef;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::admin::users::UserAdmin;
use litellm_app::admission::{AdmissionFailure, AdmissionShape};
use litellm_app::auth::AuthError;
use litellm_app::config::{InvalidationScope, ReloadConfig, Reloader};
use litellm_app::error::AppError;
use litellm_app::identity::providers::{
    IdentityError, JwtKeyMappingDraft, MappingDraft, MappingTargetSpec,
};
use litellm_app::jobs::{Job, Schedule};
use litellm_app::license::{
    Gate, GateCounters, GatedConfigEntry, GatedConfigSource, GatedObject, ImportStatus,
    LicenseAdminFlows, LicenseApi, LicenseClockTick, LicenseError, LicenseEvaluator, LicenseHandle,
    LicenseService, LicenseStateRecord, LicenseUsageReconcile, RuntimeDecision,
};
use litellm_app::ops::{PostgresHealth, Readiness, ReadinessConfig, RedisHealth};
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::credential::{CredentialKind, CredentialPayload};
use litellm_domain::identity::mapping::MappingMatch;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{ApiKeyId, EventId, InstanceId, LicenseId, OrgId, TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{GatedConfig, WriteClass};
use litellm_domain::license::limits::{LimitPoint, Limits};
use litellm_domain::license::select::CandidateStatus;
use litellm_domain::secret_ref::SecretField;
use litellm_domain::state::license::LicenseState;
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::admin_users::{PgServiceAccountTagRepo, PgUserAdminRepo};
use litellm_infra_postgres::auth::PgPrincipalRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_secrets::KeyRing;
use litellm_license_signer::{sign_license, sign_srl};
use litellm_ports::auth::PrincipalRepo;
use litellm_ports::clock::Clock;
use litellm_ports::config::{ConfigScope, SnapshotSource};
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::identity::{ProviderDraft, ProviderPatch};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::keys::KeyError;
use litellm_ports::license::{
    ClockReading, FeatureAlert, GatedWrite, LicenseImport, LicenseInputs, LicenseRejection,
    LicenseRepo, LicenseRepoError, LimitContext, LimitRejected, NewLicenseRow, NewSrlRow,
    RecordOutcome, SrlImport, StateRecord, UsageDrift,
};
use litellm_ports::secrets::{KekId, KekStore};
use litellm_ports::tenancy::{
    Actor, AuditActorKind, AuditEntry, CascadeMode, NewOrg, NewServiceAccount, NewTeam, NewUser,
    TenancyError, TenancyRepo,
};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;
use ulid::Ulid;
use zeroize::Zeroizing;

use super::admission::e2e::{Setup, Stack, policy, rates};
use super::identity::network::Rig as NetRig;
use super::identity::providers;
use super::keys::{body, request};
use super::tenancy::{at, session};
use crate::http_identity::admin_license::core_http_survives;
use crate::infra_postgres::billing::monthly;
use crate::support::license_kit::Condition;
use crate::support::{bounded, capture_logs};

const DAY: SignedDuration = SignedDuration::from_hours(24);
const MARGIN: SignedDuration = SignedDuration::from_mins(10);
const POLL_DEADLINE: Duration = Duration::from_secs(20);

type Service = LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>;
type Evaluator = LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>;
type TestGate = Gate<PgLicenseRepo, UlidGen>;

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    keys: TestKeys,
    repo: PgLicenseRepo,
    handle: LicenseHandle,
    evaluator: Evaluator,
    service: Service,
    gate: TestGate,
    tenancy: Tenancy<PgTenancyRepo, UlidGen>,
    counters: Arc<GateCounters>,
    root: Actor,
}

async fn connect(db: &TestDb) -> PgPools {
    PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-app-license".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap()
}

async fn setup(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = connect(&db).await;
    let root_user = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
        to_uuid(root_user.ulid())
    )
    .execute(&pool)
    .await
    .unwrap();
    let keys = TestKeys::load().unwrap();
    let repo = PgLicenseRepo::new(&pools, Arc::new(UlidGen));
    let (handle, writer) = LicenseHandle::new();
    let verifier = || Ed25519Verifier::new(keys.trusted().unwrap());
    let evaluator = LicenseEvaluator::new(repo.clone(), verifier(), writer);
    let counters = Arc::new(GateCounters::default());
    let service = LicenseService::new(
        repo.clone(),
        verifier(),
        handle.clone(),
        Arc::clone(&counters),
        UlidGen,
    );
    let gate = Gate::new(handle.clone(), repo.clone(), UlidGen, Arc::clone(&counters));
    let tenancy = Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, handle.clone());
    Env {
        db,
        pool,
        pools,
        keys,
        repo,
        handle,
        evaluator,
        service,
        gate,
        tenancy,
        counters,
        root: session(root_user, at(Role::PlatformAdmin, RoleScope::Platform)),
    }
}

struct Spec {
    id: LicenseId,
    issued_at: Timestamp,
    not_before: Timestamp,
    expires_at: Timestamp,
    features: Vec<&'static str>,
    min_srl_sequence: Option<u64>,
    limits: Value,
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    /// A license valid from 200 days before `now` until `expires_at`.
    async fn spec(&self, expires_at: Timestamp) -> Spec {
        let now = self.pg_now().await;
        Spec {
            id: LicenseId::new(Ulid::new()),
            issued_at: now - DAY,
            not_before: now - DAY * 200,
            expires_at,
            features: vec!["scim"],
            min_srl_sequence: None,
            limits: json!({}),
        }
    }

    fn license(&self, spec: &Spec) -> Vec<u8> {
        let key = self.keys.key("lic-test-a").unwrap();
        let mut payload = json!({
            "license_id": spec.id.to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": spec.issued_at.to_string(),
            "not_before": spec.not_before.to_string(),
            "expires_at": spec.expires_at.to_string(),
            "grace_days": 14,
            "features": spec.features,
            "limits": spec.limits,
        });
        if let Some(min) = spec.min_srl_sequence {
            payload["min_srl_sequence"] = json!(min);
        }
        let payload = serde_json::to_vec(&payload).unwrap();
        sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap()
    }

    fn srl(&self, sequence: u64, revoked: &[LicenseId]) -> Vec<u8> {
        let key = self.keys.key("srl-test-a").unwrap();
        let revoked: Vec<Value> = revoked
            .iter()
            .map(|id| {
                json!({
                    "license_id": id.to_string(),
                    "revoked_at": "2026-01-01T00:00:00Z",
                    "reason": "test",
                })
            })
            .collect();
        let payload = serde_json::to_vec(&json!({
            "srl_id": format!("srl-{sequence}"),
            "sequence": sequence,
            "issued_at": "2026-01-01T00:00:00Z",
            "revoked": revoked,
        }))
        .unwrap();
        sign_srl(&payload, &key.signer(), &key.trusted_key()).unwrap()
    }

    async fn import(&self, envelope: Vec<u8>) {
        self.service
            .import(&self.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
    }

    async fn audit_count(&self, action: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
            action
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn license_alerts(&self, alert_type: &str) -> Vec<Option<String>> {
        sqlx::query_scalar!(
            "SELECT dedup_key FROM event_outbox
             WHERE kind = 'license' AND metadata->>'alert_type' = $1 ORDER BY created_seq",
            alert_type
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    async fn wait_for_alert(&self, alert_type: &str) -> Vec<Option<String>> {
        let deadline = Instant::now() + POLL_DEADLINE;
        loop {
            let alerts = self.license_alerts(alert_type).await;
            if !alerts.is_empty() {
                return alerts;
            }
            assert!(Instant::now() < deadline, "no `{alert_type}` alert in time");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn stored_envelope(&self, id: LicenseId) -> (Vec<u8>, bool) {
        let r = sqlx::query!(
            r#"SELECT envelope, removed_at IS NOT NULL AS "removed!" FROM licenses WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (r.envelope, r.removed)
    }

    async fn license_rows(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM licenses"#)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    fn status_of(&self, id: LicenseId) -> CandidateStatus {
        self.service
            .list(&self.root)
            .unwrap()
            .into_iter()
            .find(|l| l.id == id)
            .unwrap()
            .status
    }
}

fn flip_signature_char(envelope: &[u8]) -> Vec<u8> {
    let marker = b"\"signature\":\"";
    let at = envelope
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap()
        + marker.len()
        + 10;
    let mut tampered = envelope.to_vec();
    tampered[at] = if tampered[at] == b'A' { b'B' } else { b'A' };
    tampered
}

fn object(id: &str) -> GatedObject {
    GatedObject {
        kind: "team",
        id: id.to_owned(),
        org: None,
    }
}

fn cidrs(items: &[&str]) -> GatedConfig {
    GatedConfig::Cidrs(items.iter().map(|c| c.parse().unwrap()).collect())
}

#[tokio::test]
async fn state_walks_valid_expiring_grace_lapsed() {
    bounded(async {
        let cases = [
            ("license_state_valid", DAY * 31, LicenseState::Valid),
            (
                "license_state_expiring",
                DAY * 30 - MARGIN,
                LicenseState::Expiring,
            ),
            ("license_state_grace", -MARGIN, LicenseState::Grace),
            (
                "license_state_lapsed",
                -(DAY * 14) - MARGIN,
                LicenseState::Lapsed,
            ),
        ];
        for (case, offset, want) in cases {
            let env = setup(case).await;
            let spec = env.spec(env.pg_now().await + offset).await;
            env.import(env.license(&spec)).await;
            let mut generation = env.handle.subscribe();
            assert_eq!(*generation.borrow_and_update(), 0);

            let evaluation = env.evaluator.evaluate_once().await.unwrap();

            assert_eq!(evaluation.state, want, "{case}");
            assert_eq!(evaluation.effective_license, Some(spec.id), "{case}");
            assert_eq!(
                evaluation.grace_until,
                Some(spec.expires_at + DAY * 14),
                "{case}"
            );
            assert_eq!(env.handle.load().state, want, "{case}");
            assert_eq!(*generation.borrow(), 1, "{case}");
            let published = env.handle.published();
            assert_eq!(published.recorded_state, LicenseState::Community, "{case}");
            assert_eq!(published.evaluation, evaluation, "{case}");
            env.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn pending_until_not_before_and_srl() {
    bounded(async {
        let env = setup("license_pending").await;
        let now = env.pg_now().await;
        let mut future = env.spec(now + DAY * 200).await;
        future.not_before = now + MARGIN;
        env.import(env.license(&future)).await;
        let pending = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(pending.state, LicenseState::Pending);
        assert_eq!(pending.effective_license, None);
        assert!(pending.features.iter().next().is_none());
        env.close().await;

        let env = setup("license_pending_srl").await;
        let mut gated = env.spec(env.pg_now().await + DAY * 100).await;
        gated.min_srl_sequence = Some(3);
        env.import(env.license(&gated)).await;
        assert_eq!(
            env.evaluator.evaluate_once().await.unwrap().state,
            LicenseState::Pending
        );
        env.import(env.srl(2, &[])).await;
        assert_eq!(
            env.evaluator.evaluate_once().await.unwrap().state,
            LicenseState::Pending
        );
        env.import(env.srl(3, &[])).await;
        let valid = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(valid.state, LicenseState::Valid);
        assert_eq!(valid.effective_license, Some(gated.id));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn srl_import_revokes_without_grace() {
    bounded(async {
        let env = setup("license_srl_revokes").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        let envelope = env.license(&spec);
        env.import(envelope.clone()).await;
        assert_eq!(
            env.evaluator.evaluate_once().await.unwrap().state,
            LicenseState::Valid
        );

        env.import(env.srl(1, &[spec.id])).await;
        let revoked = env.evaluator.evaluate_once().await.unwrap();

        assert_eq!(revoked.state, LicenseState::Community);
        assert_eq!(revoked.effective_license, None);
        assert_eq!(env.status_of(spec.id), CandidateStatus::Revoked);
        assert_eq!(env.stored_envelope(spec.id).await, (envelope, false));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_signature_never_blocks_core() {
    bounded(async {
        let env = setup("license_invalid_signature").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        let envelope = env.license(&spec);
        env.import(envelope.clone()).await;
        assert_eq!(
            env.evaluator.evaluate_once().await.unwrap().state,
            LicenseState::Valid
        );

        let tampered = flip_signature_char(&envelope);
        sqlx::query!(
            "UPDATE licenses SET envelope = $2 WHERE id = $1",
            to_uuid(spec.id.ulid()),
            tampered
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let evaluation = env.evaluator.evaluate_once().await.unwrap();

        assert_eq!(evaluation.state, LicenseState::Community);
        assert_eq!(evaluation.effective_license, None);
        assert_eq!(env.status_of(spec.id), CandidateStatus::Invalid);
        assert_eq!(env.stored_envelope(spec.id).await, (tampered, false));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn newest_valid_license_wins_and_old_resurfaces() {
    bounded(async {
        let env = setup("license_newest_wins").await;
        let mut older = env.spec(env.pg_now().await + DAY * 100).await;
        older.issued_at -= DAY;
        older.features = vec!["scim"];
        let mut newer = env.spec(env.pg_now().await + DAY * 100).await;
        newer.features = vec!["saml_sso"];
        env.import(env.license(&older)).await;
        env.import(env.license(&newer)).await;

        let both = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(both.effective_license, Some(newer.id));
        assert_eq!(
            both.features.iter().collect::<Vec<_>>(),
            vec![FeatureId::SamlSso]
        );
        assert_eq!(env.status_of(older.id), CandidateStatus::Superseded);
        assert_eq!(env.status_of(newer.id), CandidateStatus::Effective);

        env.service.remove(&env.root, newer.id).await.unwrap();
        let resurfaced = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(resurfaced.effective_license, Some(older.id));
        assert_eq!(
            resurfaced.features.iter().collect::<Vec<_>>(),
            vec![FeatureId::Scim]
        );
        assert_eq!(
            env.service.remove(&env.root, newer.id).await,
            Err(LicenseError::NotFound)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn import_requires_platform_admin_and_idempotency_key() {
    bounded(async {
        let env = setup("license_import_authz").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        let envelope = vec![env.license(&spec)];
        let org_admin = session(
            UserId::new(Ulid::new()),
            at(Role::OrgAdmin, RoleScope::Org(OrgId::new(Ulid::new()))),
        );
        assert_eq!(
            env.service.import(&org_admin, &envelope, "k0").await,
            Err(LicenseError::Forbidden)
        );
        assert_eq!(
            env.service.remove(&org_admin, spec.id).await,
            Err(LicenseError::Forbidden)
        );
        assert_eq!(
            env.service.import_srl(&org_admin, &env.srl(1, &[])).await,
            Err(LicenseError::Forbidden)
        );

        let first = env
            .service
            .import(&env.root, &envelope, "k1")
            .await
            .unwrap();
        assert_eq!(first.licenses, vec![(spec.id, ImportStatus::Inserted)]);
        let mut other = env.spec(spec.expires_at + DAY).await;
        other.features = vec!["saml_sso"];
        let different = vec![env.license(&other)];
        assert_eq!(
            env.service.import(&env.root, &different, "k1").await,
            Err(LicenseError::IdempotencyMismatch)
        );
        assert_eq!(env.license_rows().await, 1);
        assert_eq!(
            env.service.import(&env.root, &envelope, "k1").await,
            Ok(first)
        );
        for key in [String::new(), "k".repeat(256)] {
            assert!(matches!(
                env.service.import(&env.root, &different, &key).await,
                Err(LicenseError::Validation(_))
            ));
        }
        assert_eq!(env.license_rows().await, 1);
        let again = env
            .service
            .import(&env.root, &envelope, "k3")
            .await
            .unwrap();
        assert_eq!(
            again.licenses,
            vec![(spec.id, ImportStatus::AlreadyImported)]
        );
        assert_eq!(env.license_rows().await, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn import_rejects_before_writing_and_maps_repo_conflicts() {
    bounded(async {
        let env = setup("license_import_rejects").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        let envelope = env.license(&spec);

        let tampered = flip_signature_char(&envelope);
        let rejected = env
            .service
            .import(&env.root, &[tampered, envelope.clone()], "r1")
            .await;
        assert_eq!(
            rejected,
            Err(LicenseError::Rejected(LicenseRejection::BadSignature))
        );
        assert_eq!(env.license_rows().await, 0);
        assert_eq!(env.audit_count("license.rejected").await, 1);

        let garbage = env
            .service
            .import(&env.root, &[b"{\"format\":\"nope\"}".to_vec()], "r2")
            .await;
        assert!(matches!(garbage, Err(LicenseError::Rejected(_))));

        env.import(envelope).await;
        let mut other = env.spec(spec.expires_at + DAY).await;
        other.id = spec.id;
        let conflict = env
            .service
            .import(&env.root, &[env.license(&other)], "r3")
            .await;
        assert_eq!(conflict, Err(LicenseError::Duplicate));

        env.import(env.srl(5, &[])).await;
        assert_eq!(
            env.service.import_srl(&env.root, &env.srl(5, &[])).await,
            Ok(5)
        );
        assert_eq!(
            env.service
                .import_srl(&env.root, &env.srl(5, &[spec.id]))
                .await,
            Err(LicenseError::SrlRollback {
                stored: 5,
                offered: 5
            })
        );
        assert_eq!(
            env.service.import_srl(&env.root, &env.srl(6, &[])).await,
            Ok(6)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn import_batch_applies_srl_then_licenses() {
    bounded(async {
        let env = setup("license_import_batch").await;
        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.min_srl_sequence = Some(4);
        let batch = [env.license(&spec), env.srl(4, &[])];

        let report = env.service.import(&env.root, &batch, "b1").await.unwrap();

        assert_eq!(report.srl, Some(4));
        assert_eq!(report.licenses, vec![(spec.id, ImportStatus::Inserted)]);
        assert_eq!(
            env.evaluator.evaluate_once().await.unwrap().state,
            LicenseState::Valid
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn view_entitlements_and_deployment_identity() {
    bounded(async {
        let env = setup("license_view").await;
        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.limits = json!({"max_users": 10});
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();

        let view = env.service.view(&env.root).unwrap();
        assert_eq!(view.state, LicenseState::Valid);
        assert_eq!(view.effective.map(|l| l.id), Some(spec.id));
        assert_eq!(view.features, vec![FeatureId::Scim]);
        assert_eq!(view.limits.max_users, Some(10));
        assert!(
            ["users", "orgs", "teams", "idp_users"]
                .iter()
                .all(|c| view.usage.contains_key(*c))
        );
        assert_eq!(view.grace_until, Some(spec.expires_at + DAY * 14));
        assert_eq!(view.rollback_detected_at, None);

        let entitlements = env.service.entitlements(&env.root).unwrap();
        assert_eq!(entitlements.len(), FeatureId::COUNT);
        assert_eq!(entitlements.get("scim"), Some(&true));
        assert_eq!(entitlements.get("saml_sso"), Some(&false));

        let install = sqlx::query_scalar!("SELECT install_id FROM deployment_identity")
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(env.service.install_id(&env.root).await, Ok(install));

        let viewer = session(
            UserId::new(Ulid::new()),
            at(Role::PlatformViewer, RoleScope::Platform),
        );
        assert!(env.service.view(&viewer).is_ok());
        assert!(env.service.list(&viewer).is_ok());
        assert!(env.service.entitlements(&viewer).is_ok());
        assert_eq!(
            env.service.install_id(&viewer).await,
            Err(LicenseError::Forbidden)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn gate_write_and_runtime_semantics() {
    bounded(async {
        let env = setup("license_gate").await;
        let ip = FeatureId::ScopedIpAllowlist;
        let wide = cidrs(&["10.0.0.0/8", "192.168.0.0/16"]);
        let narrow = cidrs(&["10.0.0.0/8"]);

        let denied = env
            .gate
            .check_write(&env.root, ip, None, Some(&narrow), &object("t1"))
            .await;
        assert_eq!(denied, Err(LicenseError::LicenseRequired { feature: ip }));
        let expand = env
            .gate
            .check_write(&env.root, ip, Some(&narrow), Some(&wide), &object("t1"))
            .await;
        assert_eq!(expand, Err(LicenseError::LicenseRequired { feature: ip }));
        assert_eq!(env.audit_count("license.gated_write_denied").await, 2);
        let target = sqlx::query!(
            "SELECT target_kind, target_id, details FROM audit_log WHERE action = 'license.gated_write_denied' ORDER BY at LIMIT 1"
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            (target.target_kind.as_str(), target.target_id.as_str()),
            ("team", "t1")
        );
        assert_eq!(target.details["feature"], "scoped_ip_allowlist");
        assert_eq!(target.details["write_class"], "create");

        let narrowed = env
            .gate
            .check_write(&env.root, ip, Some(&wide), Some(&narrow), &object("t1"))
            .await;
        assert_eq!(narrowed, Ok(WriteClass::Narrow));
        let deleted = env
            .gate
            .check_write(&env.root, ip, Some(&narrow), None, &object("t1"))
            .await;
        assert_eq!(deleted, Ok(WriteClass::Delete));
        let neutral = env
            .gate
            .check_write(&env.root, ip, Some(&narrow), Some(&narrow), &object("t1"))
            .await;
        assert_eq!(neutral, Ok(WriteClass::Neutral));
        assert_eq!(env.audit_count("license.gated_config_narrowed").await, 2);
        assert_eq!(env.audit_count("license.gated_write_denied").await, 2);

        let skip = FeatureId::UiCustomization;
        assert_eq!(env.gate.runtime(skip, "console"), RuntimeDecision::Skip);
        assert_eq!(env.gate.runtime(skip, "console"), RuntimeDecision::Skip);
        assert_eq!(env.counters.skipped_total(skip), 2);
        let alerts = env.wait_for_alert("license_feature_skipped").await;
        assert_eq!(alerts.len(), 1);
        let key = alerts[0].as_deref().unwrap();
        assert!(
            key.starts_with("license_feature_skipped:ui_customization:console:"),
            "{key}"
        );

        let block = FeatureId::SamlSso;
        assert_eq!(env.gate.runtime(block, "org-a"), RuntimeDecision::Block);
        assert_eq!(env.counters.blocked_total(block), 1);
        assert_eq!(env.wait_for_alert("license_feature_blocked").await.len(), 1);
        assert_eq!(env.gate.runtime(ip, "team-1"), RuntimeDecision::Allowed);
        assert_eq!(env.counters.blocked_total(ip) + env.counters.skipped_total(ip), 0);
        let view = env.service.view(&env.root).unwrap();
        assert_eq!(view.skipped_by_feature.get("ui_customization"), Some(&2));
        assert_eq!(view.blocked_by_feature.get("saml_sso"), Some(&1));

        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.features = vec!["scoped_ip_allowlist", "ui_customization", "saml_sso"];
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();
        let created = env
            .gate
            .check_write(&env.root, ip, None, Some(&narrow), &object("t2"))
            .await;
        assert_eq!(created, Ok(WriteClass::Create));
        assert_eq!(env.gate.runtime(skip, "console"), RuntimeDecision::Allowed);
        assert_eq!(env.gate.runtime(block, "org-a"), RuntimeDecision::Allowed);
        assert_eq!(env.audit_count("license.gated_write_denied").await, 2);
        assert_eq!(env.counters.skipped_total(skip), 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn evaluator_reloads_on_global_revision() {
    bounded(async {
        let first = setup("license_reload").await;
        let listen_name = format!("litellm-test-license-listen-{}", Ulid::new());
        let source =
            PgSnapshotSource::new(&first.pools, SecretValue::new(first.db.url()), listen_name);
        let catalog = PgCatalogStore::new(&first.pools, Arc::new(UlidGen));
        let (mut reloader, snapshot) = Reloader::new(
            source,
            catalog,
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        let shutdown = CancellationToken::new();
        let reload = tokio::spawn(reloader.run(shutdown.clone()));

        let (handle_b, writer_b) = LicenseHandle::new();
        let second = Arc::new(LicenseEvaluator::new(
            first.repo.clone(),
            Ed25519Verifier::new(first.keys.trusted().unwrap()),
            writer_b,
        ));
        let run = tokio::spawn({
            let second = Arc::clone(&second);
            let shutdown = shutdown.clone();
            async move { second.run(snapshot, shutdown).await }
        });
        assert_eq!(handle_b.load().state, LicenseState::Community);

        let spec = first.spec(first.pg_now().await + DAY * 100).await;
        first.import(first.license(&spec)).await;

        let mut generation = handle_b.subscribe();
        let deadline = Instant::now() + POLL_DEADLINE;
        while handle_b.load().state != LicenseState::Valid {
            let wait = deadline.saturating_duration_since(Instant::now());
            tokio::time::timeout(wait, generation.changed())
                .await
                .expect("the second evaluator did not reload on the global revision")
                .unwrap();
        }
        assert_eq!(handle_b.load().effective_license, Some(spec.id));
        assert_eq!(
            handle_b.load().features.iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([FeatureId::Scim])
        );

        shutdown.cancel();
        reload.await.unwrap();
        run.await.unwrap();
        first.close().await;
    })
    .await;
}

#[tokio::test]
async fn srl_in_a_batch_is_replayed_or_rolled_back_by_sequence() {
    bounded(async {
        let env = setup("license_batch_srl").await;
        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.min_srl_sequence = Some(4);
        let batch = [env.license(&spec), env.srl(4, &[])];
        env.service.import(&env.root, &batch, "s1").await.unwrap();

        let replay = env.service.import(&env.root, &batch, "s2").await.unwrap();
        assert_eq!(replay.srl, Some(4));
        assert_eq!(
            replay.licenses,
            vec![(spec.id, ImportStatus::AlreadyImported)]
        );

        let newer = env.spec(env.pg_now().await + DAY * 100).await;
        let stale = [env.license(&newer), env.srl(3, &[])];
        assert_eq!(
            env.service.import(&env.root, &stale, "s3").await,
            Err(LicenseError::SrlRollback {
                stored: 4,
                offered: 3
            })
        );
        assert_eq!(env.license_rows().await, 1);
        env.close().await;
    })
    .await;
}

struct ScriptedRepo {
    inner: PgLicenseRepo,
    inputs: LicenseInputs,
    fail: Arc<AtomicBool>,
    loads: Arc<AtomicUsize>,
    fail_writes: Arc<AtomicBool>,
}

impl ScriptedRepo {
    fn refuse_when_writes_fail(&self) -> Result<(), LicenseRepoError> {
        if self.fail_writes.load(Ordering::SeqCst) {
            return Err(LicenseRepoError::Persistence(
                "scripted write failure".to_owned(),
            ));
        }
        Ok(())
    }
}

impl LicenseRepo for ScriptedRepo {
    async fn load_inputs(&self) -> Result<LicenseInputs, LicenseRepoError> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        if self.fail.load(Ordering::SeqCst) {
            return Err(LicenseRepoError::Persistence("scripted failure".to_owned()));
        }
        Ok(self.inputs.clone())
    }

    async fn import_license(
        &self,
        audit: &AuditEntry,
        idem: Option<&IdempotencyKey>,
        row: &NewLicenseRow,
    ) -> Result<LicenseImport, LicenseRepoError> {
        self.inner.import_license(audit, idem, row).await
    }

    async fn remove_license(
        &self,
        audit: &AuditEntry,
        id: LicenseId,
    ) -> Result<(), LicenseRepoError> {
        self.inner.remove_license(audit, id).await
    }

    async fn import_srl(
        &self,
        audit: &AuditEntry,
        idem: Option<&IdempotencyKey>,
        row: &NewSrlRow,
    ) -> Result<SrlImport, LicenseRepoError> {
        self.inner.import_srl(audit, idem, row).await
    }

    async fn record_rejection(
        &self,
        audit: &AuditEntry,
        reason: &str,
        envelope_sha256: [u8; 32],
    ) -> Result<(), LicenseRepoError> {
        self.refuse_when_writes_fail()?;
        self.inner
            .record_rejection(audit, reason, envelope_sha256)
            .await
    }

    async fn record_gated_write(
        &self,
        audit: &AuditEntry,
        write: &GatedWrite,
    ) -> Result<(), LicenseRepoError> {
        self.refuse_when_writes_fail()?;
        self.inner.record_gated_write(audit, write).await
    }

    async fn record_feature_alert(&self, alert: &FeatureAlert) -> Result<(), LicenseRepoError> {
        self.refuse_when_writes_fail()?;
        self.inner.record_feature_alert(alert).await
    }

    async fn clock_reading(&self) -> Result<ClockReading, LicenseRepoError> {
        self.inner.clock_reading().await
    }

    async fn tick_clock(&self, lease: &LeaderLease) -> Result<ClockReading, LicenseRepoError> {
        self.inner.tick_clock(lease).await
    }

    async fn startup_high_water(&self) -> Result<Timestamp, LicenseRepoError> {
        self.inner.startup_high_water().await
    }

    async fn record_state(
        &self,
        lease: &LeaderLease,
        rec: &StateRecord,
    ) -> Result<RecordOutcome, LicenseRepoError> {
        self.inner.record_state(lease, rec).await
    }

    async fn clear_over_limit(
        &self,
        lease: &LeaderLease,
        limits: &Limits,
    ) -> Result<bool, LicenseRepoError> {
        self.inner.clear_over_limit(lease, limits).await
    }

    async fn reconcile_usage(
        &self,
        lease: &LeaderLease,
    ) -> Result<Vec<UsageDrift>, LicenseRepoError> {
        self.inner.reconcile_usage(lease).await
    }
}

async fn next_generation(generation: &mut tokio::sync::watch::Receiver<u64>) {
    tokio::time::timeout(Duration::from_secs(5), generation.changed())
        .await
        .expect("no evaluation was published")
        .unwrap();
}

async fn wait_for_loads(loads: &AtomicUsize, want: usize) {
    for _ in 0..1000 {
        if loads.load(Ordering::SeqCst) >= want {
            tokio::time::sleep(Duration::from_millis(1)).await;
            return;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    panic!("the evaluator did not load {want} times");
}

#[tokio::test]
async fn run_evaluates_at_start_every_minute_and_keeps_the_last_evaluation_on_failure() {
    async {
        let env = setup("license_run_period").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        env.import(env.license(&spec)).await;
        let listen_name = format!("litellm-test-license-listen-{}", Ulid::new());
        let source = PgSnapshotSource::new(&env.pools, SecretValue::new(env.db.url()), listen_name);
        let catalog = PgCatalogStore::new(&env.pools, Arc::new(UlidGen));
        let (_reloader, snapshot) = Reloader::new(
            source,
            catalog,
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        let fail = Arc::new(AtomicBool::new(false));
        let loads = Arc::new(AtomicUsize::new(0));
        let repo = ScriptedRepo {
            inner: env.repo.clone(),
            inputs: env.repo.load_inputs().await.unwrap(),
            fail: Arc::clone(&fail),
            loads: Arc::clone(&loads),
            fail_writes: Arc::new(AtomicBool::new(false)),
        };
        let (handle, writer) = LicenseHandle::new();
        let evaluator = Arc::new(LicenseEvaluator::new(
            repo,
            Ed25519Verifier::new(env.keys.trusted().unwrap()),
            writer,
        ));
        let mut generation = handle.subscribe();

        tokio::time::pause();
        let shutdown = CancellationToken::new();
        let run = tokio::spawn({
            let evaluator = Arc::clone(&evaluator);
            let shutdown = shutdown.clone();
            async move { evaluator.run(snapshot, shutdown).await }
        });

        wait_for_loads(&loads, 1).await;
        next_generation(&mut generation).await;
        assert_eq!(handle.load().state, LicenseState::Valid);

        fail.store(true, Ordering::SeqCst);
        tokio::time::advance(Duration::from_secs(59)).await;
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        tokio::time::advance(Duration::from_secs(1)).await;
        wait_for_loads(&loads, 2).await;
        assert_eq!(handle.load().state, LicenseState::Valid);
        assert_eq!(*generation.borrow(), 1);

        fail.store(false, Ordering::SeqCst);
        tokio::time::advance(Duration::from_secs(60)).await;
        wait_for_loads(&loads, 3).await;
        next_generation(&mut generation).await;
        assert_eq!(*generation.borrow(), 2);

        shutdown.cancel();
        run.await.unwrap();
        tokio::time::resume();
        env.close().await;
    }
    .await;
}

#[tokio::test]
async fn unknown_features_and_limits_warn_once_per_evaluation() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let env = setup("license_unknown_names").await;
        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.features = vec!["scim", "feature_from_the_future"];
        spec.limits = json!({"max_users": 5, "max_widgets": 3});
        env.import(env.license(&spec)).await;
        let needle = "names features or limits this binary does not know";

        env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(logs.text().matches(needle).count(), 1);
        env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(logs.text().matches(needle).count(), 2);
        assert!(logs.text().contains("feature_from_the_future"));
        assert!(logs.text().contains("max_widgets"));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn gate_alert_without_a_runtime_is_not_suppressed() {
    bounded(async {
        let env = setup("license_gate_no_runtime").await;
        let feature = FeatureId::UiCustomization;
        let gate = env.gate.clone();
        let decision = std::thread::spawn(move || gate.runtime(feature, "console"))
            .join()
            .unwrap();
        assert_eq!(decision, RuntimeDecision::Skip);

        assert_eq!(env.gate.runtime(feature, "console"), RuntimeDecision::Skip);
        assert_eq!(env.wait_for_alert("license_feature_skipped").await.len(), 1);
        assert_eq!(env.counters.skipped_total(feature), 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_batch_that_failed_midway_replays_its_committed_writes_and_runs_the_rest() {
    bounded(async {
        let env = setup("license_batch_partial").await;
        let first = env.spec(env.pg_now().await + DAY * 100).await;
        let taken = env.spec(env.pg_now().await + DAY * 100).await;
        env.import(env.license(&taken)).await;
        let mut clash = env.spec(env.pg_now().await + DAY * 100).await;
        clash.id = taken.id;
        clash.features = vec!["saml_sso"];
        let batch = [env.license(&first), env.license(&clash)];

        let failed = env.service.import(&env.root, &batch, "partial").await;
        assert_eq!(failed, Err(LicenseError::Duplicate));
        assert_eq!(env.license_rows().await, 2);

        sqlx::query!(
            "DELETE FROM licenses WHERE id = $1",
            to_uuid(taken.id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let replay = env
            .service
            .import(&env.root, &batch, "partial")
            .await
            .unwrap();

        assert_eq!(
            replay.licenses,
            vec![
                (first.id, ImportStatus::Inserted),
                (clash.id, ImportStatus::Inserted)
            ]
        );
        assert_eq!(env.license_rows().await, 2);
        env.close().await;
    })
    .await;
}

const CLOCK_JOB: &str = "license_clock_tick";
const STATE_JOB: &str = "license_state_record";
const USAGE_JOB: &str = "license_usage_reconcile";

fn lease(job: &'static str, epoch: u64) -> LeaderLease {
    LeaderLease {
        job: JobName(job),
        epoch: LeaderEpoch(epoch),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

impl Env {
    async fn elect(&self, job: &'static str, epoch: u64) -> LeaderLease {
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
            job,
            i64::try_from(epoch).unwrap()
        )
        .execute(&self.pool)
        .await
        .unwrap();
        lease(job, epoch)
    }

    fn state_job(&self) -> LicenseStateRecord<PgLicenseRepo> {
        LicenseStateRecord {
            repo: self.repo.clone(),
            handle: self.handle.clone(),
        }
    }

    fn usage_job(&self) -> LicenseUsageReconcile<PgLicenseRepo> {
        LicenseUsageReconcile {
            repo: self.repo.clone(),
            handle: self.handle.clone(),
        }
    }

    async fn stored_state(&self) -> String {
        sqlx::query_scalar!("SELECT state FROM license_state")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn over_limit_set(&self) -> bool {
        sqlx::query_scalar!(r#"SELECT over_limit_since IS NOT NULL AS "set!" FROM license_state"#)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn active_users(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM users WHERE deleted_at IS NULL AND status = 'active'"#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn clock_rollback_keeps_t_eval_and_alerts() {
    bounded(async {
        let env = setup("license_job_clock_rollback").await;
        let spec = env.spec(env.pg_now().await + SignedDuration::from_hours(12)).await;
        env.import(env.license(&spec)).await;
        let leader = env.elect(CLOCK_JOB, 1).await;
        let tick = LicenseClockTick {
            repo: env.repo.clone(),
        };
        sqlx::query!("UPDATE license_clock SET high_water_at = transaction_timestamp() + interval '1 day'")
            .execute(&env.pool)
            .await
            .unwrap();
        let high_water = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from high_water_at) * 1000000)::bigint AS "us!" FROM license_clock"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        let high_water = ts_from_micros(high_water).unwrap();

        tick.run_once(&leader).await.unwrap();
        let evaluation = env.evaluator.evaluate_once().await.unwrap();

        assert_eq!(evaluation.t_eval, high_water);
        assert!(evaluation.t_eval > env.pg_now().await);
        assert_eq!(evaluation.state, LicenseState::Grace);
        assert!(evaluation.rollback_detected_at.is_some());
        assert_eq!(env.audit_count("license.clock_rollback").await, 1);
        assert_eq!(env.license_alerts("license_clock_rollback").await.len(), 1);

        tick.run_once(&leader).await.unwrap();
        assert_eq!(env.audit_count("license.clock_rollback").await, 1);
        assert_eq!(env.license_alerts("license_clock_rollback").await.len(), 1);

        let stale = lease(CLOCK_JOB, 0);
        let fenced = tick.run_once(&stale).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn state_record_writes_transitions_once_with_fencing() {
    bounded(async {
        let env = setup("license_job_state_record").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();
        let leader = env.elect(STATE_JOB, 2).await;
        let deposed = lease(STATE_JOB, 1);
        let (first, second) = (env.state_job(), env.state_job());

        let fenced = first.run_once(&deposed).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        assert_eq!(env.stored_state().await, "community");
        assert_eq!(env.audit_count("license.state_changed").await, 0);

        let (a, b) = tokio::join!(first.run_once(&leader), second.run_once(&leader));
        a.unwrap();
        b.unwrap();

        assert_eq!(env.stored_state().await, "valid");
        assert_eq!(env.audit_count("license.state_changed").await, 1);
        env.evaluator.evaluate_once().await.unwrap();
        first.run_once(&leader).await.unwrap();
        assert_eq!(env.audit_count("license.state_changed").await, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn daily_alerts_are_deduplicated_per_day() {
    bounded(async {
        let env = setup("license_job_daily_alerts").await;
        let spec = env.spec(env.pg_now().await + DAY * 10).await;
        env.import(env.license(&spec)).await;
        let leader = env.elect(STATE_JOB, 1).await;
        let job = env.state_job();
        let mut t_eval = None;

        for _ in 0..3 {
            let evaluation = env.evaluator.evaluate_once().await.unwrap();
            assert_eq!(evaluation.state, LicenseState::Expiring);
            t_eval = Some(evaluation.t_eval);
            job.run_once(&leader).await.unwrap();
        }

        let day = t_eval.unwrap().strftime("%Y-%m-%d").to_string();
        assert_eq!(
            env.license_alerts("license_expiring").await,
            vec![Some(format!("license_expiring:{day}"))]
        );
        assert_eq!(env.audit_count("license.state_changed").await, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn entering_lapsed_alerts_once() {
    bounded(async {
        let env = setup("license_job_lapsed").await;
        let spec = env.spec(env.pg_now().await - DAY * 14 - MARGIN).await;
        env.import(env.license(&spec)).await;
        let leader = env.elect(STATE_JOB, 1).await;
        let job = env.state_job();

        for _ in 0..2 {
            let evaluation = env.evaluator.evaluate_once().await.unwrap();
            assert_eq!(evaluation.state, LicenseState::Lapsed);
            job.run_once(&leader).await.unwrap();
        }

        assert_eq!(env.license_alerts("license_lapsed").await.len(), 1);

        sqlx::query!(
            "UPDATE license_clock SET high_water_at = transaction_timestamp() + interval '1 day'"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let next_day = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(next_day.state, LicenseState::Lapsed);
        job.run_once(&leader).await.unwrap();
        assert_eq!(env.license_alerts("license_lapsed").await.len(), 1);
        assert_eq!(env.stored_state().await, "lapsed");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn usage_reconcile_alerts_on_drift() {
    bounded(async {
        let env = setup("license_job_usage_drift").await;
        let leader = env.elect(USAGE_JOB, 1).await;
        let job = env.usage_job();
        let users = env.active_users().await;
        assert!(users > 0);

        job.run_once(&leader).await.unwrap();

        let value = sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = 'users'")
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(value, users);
        let alerts = env.license_alerts("license_usage_drift").await;
        let drifted: Vec<_> = alerts
            .iter()
            .flatten()
            .filter(|key| key.starts_with("license_usage_drift:users:"))
            .collect();
        assert_eq!(drifted.len(), 1, "{alerts:?}");

        job.run_once(&leader).await.unwrap();
        assert_eq!(env.license_alerts("license_usage_drift").await, alerts);

        let stale = lease(USAGE_JOB, 0);
        let fenced = job.run_once(&stale).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn usage_reconcile_clears_over_limit_only_within_the_limits() {
    bounded(async {
        let env = setup("license_job_over_limit_clear").await;
        let users = env.active_users().await;
        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.limits = json!({"max_users": users});
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();
        let leader = env.elect(USAGE_JOB, 1).await;
        let job = env.usage_job();

        sqlx::query!("UPDATE license_state SET over_limit_since = now()")
            .execute(&env.pool)
            .await
            .unwrap();
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role) VALUES ($1, 'extra@example.test', 'platform_viewer')",
            to_uuid(Ulid::new())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        job.run_once(&leader).await.unwrap();
        assert!(env.over_limit_set().await);

        sqlx::query!("DELETE FROM users WHERE email = 'extra@example.test'")
            .execute(&env.pool)
            .await
            .unwrap();
        job.run_once(&leader).await.unwrap();
        assert!(!env.over_limit_set().await);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn clear_over_limit_is_fenced_and_skipped_without_an_effective_license() {
    bounded(async {
        let env = setup("license_job_over_limit_fence").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();
        env.elect(USAGE_JOB, 2).await;
        sqlx::query!("UPDATE license_state SET over_limit_since = now()")
            .execute(&env.pool)
            .await
            .unwrap();

        let fenced = env
            .repo
            .clear_over_limit(&lease(USAGE_JOB, 1), &Limits::default())
            .await;
        assert!(
            matches!(fenced, Err(LicenseRepoError::Fenced { .. })),
            "{fenced:?}"
        );
        assert!(env.over_limit_set().await);
        env.close().await;
    })
    .await;

    bounded(async {
        let env = setup("license_job_over_limit_no_license").await;
        let leader = env.elect(USAGE_JOB, 1).await;
        sqlx::query!("UPDATE license_state SET over_limit_since = now()")
            .execute(&env.pool)
            .await
            .unwrap();
        assert!(env.handle.load().effective_license.is_none());

        env.usage_job().run_once(&leader).await.unwrap();

        assert!(env.over_limit_set().await);
        env.close().await;
    })
    .await;
}

impl Env {
    async fn count_root_user(&self) {
        sqlx::query!("UPDATE license_usage SET value = 1 WHERE name = 'users'")
            .execute(&self.pool)
            .await
            .unwrap();
    }

    async fn install_limits(&self, limits: Value) {
        let mut spec = self.spec(self.pg_now().await + DAY * 100).await;
        spec.limits = limits;
        self.import(self.license(&spec)).await;
        self.evaluator.evaluate_once().await.unwrap();
    }

    async fn usage(&self, name: &str) -> i64 {
        sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = $1", name)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn set_usage(&self, name: &str, value: i64) {
        sqlx::query!(
            "UPDATE license_usage SET value = $2 WHERE name = $1",
            name,
            value
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn over_limit_since(&self) -> Option<i64> {
        sqlx::query_scalar!(
            "SELECT (extract(epoch from over_limit_since) * 1000000)::bigint FROM license_state"
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn over_limit_alerts(&self, counter: &str) -> Vec<(String, Value)> {
        sqlx::query!(
            r#"SELECT dedup_key AS "dedup_key!", metadata FROM event_outbox
                WHERE kind = 'license' AND starts_with(dedup_key, $1) ORDER BY created_seq"#,
            format!("license_over_limit:{counter}:")
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| (r.dedup_key, r.metadata))
        .collect()
    }

    async fn user(&self, email: &str) -> UserId {
        let u = NewUser {
            email: email.to_owned(),
            platform_role: None,
        };
        self.tenancy.create_user(&self.root, u).await.unwrap()
    }

    async fn org(&self, name: &str) -> OrgId {
        let o = NewOrg {
            name: name.to_owned(),
        };
        self.tenancy.create_org(&self.root, o).await.unwrap()
    }

    async fn team(&self, org: OrgId, name: &str) -> TeamId {
        let t = NewTeam {
            org,
            name: name.to_owned(),
            limit_policy: None,
            allowed_models: None,
        };
        self.tenancy.create_team(&self.root, t).await.unwrap()
    }

    async fn assert_usage_matches_rows(&self) {
        let leader = self.elect(USAGE_JOB, 1).await;
        let drifts = self.repo.reconcile_usage(&leader).await.unwrap();
        assert_eq!(drifts, Vec::<UsageDrift>::new());
    }
}

#[tokio::test]
async fn admin_create_over_limit_succeeds_and_enters_grace() {
    bounded(async {
        let env = setup("license_limit_admin_user").await;
        env.count_root_user().await;
        env.install_limits(json!({"max_users": 2})).await;
        env.user("a@example.test").await;
        assert_eq!(env.usage("users").await, 2);
        assert_eq!(env.over_limit_since().await, None);
        assert!(env.over_limit_alerts("users").await.is_empty());

        env.user("b@example.test").await;

        assert_eq!(env.usage("users").await, 3);
        let since = env.over_limit_since().await;
        assert!(since.is_some());
        let alerts = env.over_limit_alerts("users").await;
        assert_eq!(alerts.len(), 1, "{alerts:?}");
        assert_eq!(alerts[0].1["alert_type"], "license_over_limit");
        assert_eq!(alerts[0].1["counter"], "users");
        assert_eq!(alerts[0].1["value"], 3);
        assert_eq!(alerts[0].1["limit"], 2);
        assert_eq!(env.active_users().await, 3);
        let evaluation = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(evaluation.state, LicenseState::OverLimitGrace);

        env.user("c@example.test").await;
        assert_eq!(env.usage("users").await, 4);
        assert_eq!(env.over_limit_since().await, since);
        assert_eq!(env.over_limit_alerts("users").await.len(), 1);
        let audits = sqlx::query!(
            "SELECT target_kind, target_id, details FROM audit_log
              WHERE action = 'license.limit_exceeded' ORDER BY id"
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(audits.len(), 2);
        assert_eq!(audits[0].target_kind, "license_usage");
        assert_eq!(audits[0].target_id, "users");
        assert_eq!(
            audits[0].details,
            json!({"counter": "users", "value": 3, "limit": 2, "point": "AdminCreateUser"})
        );
        assert_eq!(audits[1].details["value"], 4);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn bulk_create_users_over_max_users_succeeds_and_enters_grace() {
    bounded(async {
        let env = setup("license_limit_admin_bulk").await;
        env.count_root_user().await;
        env.install_limits(json!({"max_users": 2})).await;
        env.user("a@example.test").await;
        assert_eq!(env.usage("users").await, 2);
        assert_eq!(env.over_limit_since().await, None);

        let admin = UserAdmin::new(
            Tenancy::new(PgTenancyRepo::new(&env.pools), UlidGen, env.handle.clone()),
            PgUserAdminRepo::new(&env.pools),
            PgServiceAccountTagRepo::new(&env.pools),
            3,
        );
        let item = |email: &str| NewUser {
            email: email.to_owned(),
            platform_role: None,
        };
        let created = admin
            .bulk_create_users(
                &env.root,
                vec![item("b@example.test"), item("c@example.test")],
            )
            .await
            .unwrap();

        assert_eq!(created.len(), 2);
        assert_eq!(env.usage("users").await, 4);
        assert!(env.over_limit_since().await.is_some());
        // Design §8.17.9: the alert is `license_over_limit:<counter>:<UTC date of t_eval>`, one
        // per counter per day however many creations cross or stay over the limit.
        let alerts = env.over_limit_alerts("users").await;
        assert_eq!(alerts.len(), 1, "{alerts:?}");
        assert_eq!(alerts[0].1["counter"], "users");
        assert_eq!(alerts[0].1["limit"], 2);
        assert_eq!(env.active_users().await, 4);
        let evaluation = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(evaluation.state, LicenseState::OverLimitGrace);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn dropping_back_under_limit_clears_over_limit() {
    bounded(async {
        let env = setup("license_limit_clear").await;
        env.count_root_user().await;
        env.install_limits(json!({"max_users": 2})).await;
        env.user("a@example.test").await;
        let b = env.user("b@example.test").await;
        let c = env.user("c@example.test").await;
        assert!(env.over_limit_since().await.is_some());

        env.tenancy.disable_user(&env.root, c).await.unwrap();
        assert_eq!(env.usage("users").await, 3);
        assert!(env.over_limit_since().await.is_some());

        env.tenancy.disable_user(&env.root, b).await.unwrap();
        assert_eq!(env.usage("users").await, 2);
        assert_eq!(env.over_limit_since().await, None);
        let evaluation = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(evaluation.state, LicenseState::Valid);
        env.assert_usage_matches_rows().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_and_team_creation_cross_their_limits_and_clear_together() {
    bounded(async {
        let env = setup("license_limit_org_team").await;
        env.count_root_user().await;
        env.install_limits(json!({"max_orgs": 1, "max_teams": 1}))
            .await;
        let first = env.org("first").await;
        env.team(first, "t1").await;
        assert_eq!(env.over_limit_since().await, None);

        let second = env.org("second").await;
        assert!(env.over_limit_since().await.is_some());
        assert_eq!(env.over_limit_alerts("orgs").await.len(), 1);
        assert!(env.over_limit_alerts("teams").await.is_empty());

        let t2 = env.team(first, "t2").await;
        assert_eq!(env.over_limit_alerts("teams").await.len(), 1);
        assert_eq!(env.usage("teams").await, 2);

        env.tenancy
            .delete_team(&env.root, t2, CascadeMode::Revoke)
            .await
            .unwrap();
        assert!(env.over_limit_since().await.is_some());

        env.tenancy.delete_org(&env.root, second).await.unwrap();
        assert_eq!(env.usage("orgs").await, 1);
        assert_eq!(env.usage("teams").await, 1);
        assert_eq!(env.over_limit_since().await, None);
        env.assert_usage_matches_rows().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn community_has_no_limits() {
    bounded(async {
        let env = setup("license_limit_community").await;
        env.count_root_user().await;
        assert!(env.handle.load().effective_license.is_none());

        for n in 0..100 {
            env.org(&format!("org-{n}")).await;
        }

        assert_eq!(env.usage("orgs").await, 100);
        assert_eq!(env.usage("teams").await, 0);
        assert_eq!(env.over_limit_since().await, None);
        assert!(env.license_alerts("license_over_limit").await.is_empty());
        env.assert_usage_matches_rows().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn hard_points_reject_past_the_limit_and_roll_back() {
    bounded(async {
        let env = setup("license_limit_hard").await;
        env.count_root_user().await;
        let repo = PgTenancyRepo::new(&env.pools);
        let create = |email: &'static str, max_users: u64, max_idp_users: u64| {
            let repo = repo.clone();
            let ctx = LimitContext {
                point: LimitPoint::ScimProvision,
                limits: Some(Limits {
                    max_users: Some(max_users),
                    max_idp_users: Some(max_idp_users),
                    ..Limits::default()
                }),
                auto_router_entitled: false,
                audit_id: EventId::new(Ulid::new()),
                alert_id: EventId::new(Ulid::new()),
            };
            async move {
                let audit = AuditEntry {
                    id: EventId::new(Ulid::new()),
                    actor_kind: AuditActorKind::System,
                    actor_id: "scim".to_owned(),
                };
                let u = NewUser {
                    email: email.to_owned(),
                    platform_role: None,
                };
                repo.create_user(&audit, &u, UserId::new(Ulid::new()), &ctx)
                    .await
            }
        };

        let refused = create("a@example.test", 1, 5).await;

        assert_eq!(
            refused,
            Err(TenancyError::LicenseLimit(LimitRejected {
                counter: "users".to_owned(),
                value: 2,
                limit: 1,
            }))
        );
        assert_eq!(env.active_users().await, 1);
        assert_eq!(env.usage("users").await, 1);
        assert_eq!(env.usage("idp_users").await, 0);
        assert_eq!(env.over_limit_since().await, None);

        create("b@example.test", 5, 1).await.unwrap();
        assert_eq!(env.usage("users").await, 2);
        assert_eq!(env.usage("idp_users").await, 1);

        let refused = create("c@example.test", 5, 1).await;
        assert_eq!(
            refused,
            Err(TenancyError::LicenseLimit(LimitRejected {
                counter: "idp_users".to_owned(),
                value: 2,
                limit: 1,
            }))
        );
        assert_eq!(env.active_users().await, 2);
        assert_eq!(env.usage("users").await, 2);
        assert_eq!(env.usage("idp_users").await, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn counters_exclude_system_rows_and_service_accounts() {
    bounded(async {
        let env = setup("license_limit_scope").await;
        env.count_root_user().await;
        let org = env.org("acme").await;
        assert_eq!(env.usage("orgs").await, 1);
        assert_eq!(env.usage("teams").await, 0);
        let team = env.team(org, "core").await;
        assert_eq!(env.usage("teams").await, 1);
        let bot = NewServiceAccount {
            team,
            name: "bot".to_owned(),
            role: Role::Member,
        };
        env.tenancy
            .create_service_account(&env.root, bot)
            .await
            .unwrap();
        assert_eq!(env.usage("users").await, 1);

        let audit = AuditEntry {
            id: EventId::new(Ulid::new()),
            actor_kind: AuditActorKind::MasterKey,
            actor_id: "master".to_owned(),
        };
        PgPrincipalRepo::new(&env.pools)
            .bootstrap(
                &audit,
                UserId::new(Ulid::new()),
                "admin@example.test",
                litellm_domain::identity::password::DUMMY_PHC,
                OrgId::new(Ulid::new()),
                TeamId::new(Ulid::new()),
            )
            .await
            .unwrap();
        assert_eq!(env.usage("users").await, 2);
        assert_eq!(env.usage("orgs").await, 1);
        assert_eq!(env.usage("teams").await, 1);
        env.assert_usage_matches_rows().await;

        env.tenancy
            .delete_team(&env.root, team, CascadeMode::Revoke)
            .await
            .unwrap();
        assert_eq!(env.usage("teams").await, 0);
        env.tenancy.delete_org(&env.root, org).await.unwrap();
        assert_eq!(env.usage("orgs").await, 0);
        assert_eq!(env.usage("users").await, 2);
        env.assert_usage_matches_rows().await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn releasing_a_zero_counter_stays_at_zero() {
    bounded(async {
        let env = setup("license_limit_underflow").await;
        let org = env.org("acme").await;
        let team = env.team(org, "core").await;
        env.set_usage("teams", 0).await;

        env.tenancy
            .delete_team(&env.root, team, CascadeMode::Revoke)
            .await
            .unwrap();

        assert_eq!(env.usage("teams").await, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn disabling_releases_only_what_the_user_was_counted_for() {
    bounded(async {
        let env = setup("license_limit_disable").await;
        env.count_root_user().await;
        let provider = Ulid::new();
        sqlx::query!(
            "INSERT INTO identity_providers (id, name, kind, config, max_role)
             VALUES ($1, 'scim-provider', 'scim', '{}'::jsonb, 'member')",
            to_uuid(provider)
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let link = |user: UserId, channel: &'static str| {
            let pool = env.pool.clone();
            async move {
                sqlx::query!(
                    "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
                     VALUES ($1, $2, $3, $4, $5, 'test')",
                    to_uuid(Ulid::new()),
                    to_uuid(user.ulid()),
                    to_uuid(provider),
                    Ulid::new().to_string(),
                    channel
                )
                .execute(&pool)
                .await
                .unwrap();
            }
        };

        let deactivated = env.user("deactivated@example.test").await;
        sqlx::query!(
            "UPDATE users SET status = 'scim_deactivated' WHERE id = $1",
            to_uuid(deactivated.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        env.set_usage("users", 1).await;
        env.tenancy
            .disable_user(&env.root, deactivated)
            .await
            .unwrap();
        assert_eq!(env.usage("users").await, 1);

        let oidc = env.user("oidc@example.test").await;
        link(oidc, "platform_oidc").await;
        let scim = env.user("scim@example.test").await;
        link(scim, "scim").await;
        env.set_usage("idp_users", 2).await;
        assert_eq!(env.usage("users").await, 3);

        env.tenancy.disable_user(&env.root, oidc).await.unwrap();
        assert_eq!(env.usage("users").await, 2);
        assert_eq!(env.usage("idp_users").await, 2);

        env.tenancy.disable_user(&env.root, scim).await.unwrap();
        assert_eq!(env.usage("users").await, 1);
        assert_eq!(env.usage("idp_users").await, 1);

        env.tenancy.disable_user(&env.root, scim).await.unwrap();
        assert_eq!(env.usage("users").await, 1);
        assert_eq!(env.usage("idp_users").await, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_creates_at_the_limit_admit_exactly_one() {
    bounded(async {
        let env = setup("license_limit_race").await;
        env.count_root_user().await;
        let repo = PgTenancyRepo::new(&env.pools);
        let mut set = tokio::task::JoinSet::new();
        for n in 0..8 {
            let repo = repo.clone();
            set.spawn(async move {
                let ctx = LimitContext {
                    point: LimitPoint::ScimProvision,
                    limits: Some(Limits {
                        max_users: Some(2),
                        ..Limits::default()
                    }),
                    auto_router_entitled: false,
                    audit_id: EventId::new(Ulid::new()),
                    alert_id: EventId::new(Ulid::new()),
                };
                let audit = AuditEntry {
                    id: EventId::new(Ulid::new()),
                    actor_kind: AuditActorKind::System,
                    actor_id: "scim".to_owned(),
                };
                let u = NewUser {
                    email: format!("racer-{n}@example.test"),
                    platform_role: None,
                };
                repo.create_user(&audit, &u, UserId::new(Ulid::new()), &ctx)
                    .await
            });
        }
        let mut admitted = 0;
        while let Some(result) = set.join_next().await {
            match result.unwrap() {
                Ok(()) => admitted += 1,
                Err(TenancyError::LicenseLimit(_)) => {}
                Err(other) => panic!("unexpected {other:?}"),
            }
        }

        assert_eq!(admitted, 1);
        assert_eq!(env.active_users().await, 2);
        assert_eq!(env.usage("users").await, 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_second_bootstrap_does_not_count_again() {
    bounded(async {
        let env = setup("license_limit_bootstrap_twice").await;
        env.count_root_user().await;
        let repo = PgPrincipalRepo::new(&env.pools);
        let attempt = |email: &'static str| {
            let repo = repo.clone();
            async move {
                let audit = AuditEntry {
                    id: EventId::new(Ulid::new()),
                    actor_kind: AuditActorKind::MasterKey,
                    actor_id: "master".to_owned(),
                };
                repo.bootstrap(
                    &audit,
                    UserId::new(Ulid::new()),
                    email,
                    litellm_domain::identity::password::DUMMY_PHC,
                    OrgId::new(Ulid::new()),
                    TeamId::new(Ulid::new()),
                )
                .await
            }
        };

        attempt("first@example.test").await.unwrap();
        assert_eq!(env.usage("users").await, 2);

        assert!(attempt("second@example.test").await.is_err());
        assert_eq!(env.usage("users").await, 2);
        env.assert_usage_matches_rows().await;
        env.close().await;
    })
    .await;
}

const P6_FEATURES: [&str; 9] = [
    "saml_sso",
    "org_idp",
    "scim",
    "jwt_auth",
    "jwt_key_mapping",
    "oauth2_introspection",
    "custom_sso_webhook",
    "scoped_ip_allowlist",
    "key_route_acl",
];

const PROVIDER_FEATURES: [FeatureId; 6] = [
    FeatureId::SamlSso,
    FeatureId::OrgIdp,
    FeatureId::Scim,
    FeatureId::JwtAuth,
    FeatureId::Oauth2Introspection,
    FeatureId::CustomSsoWebhook,
];

fn provider_draft(env: &providers::Env, feature: FeatureId, name: &str) -> ProviderDraft {
    match feature {
        FeatureId::SamlSso => providers::saml(None, name),
        FeatureId::OrgIdp => providers::oidc(Some(env.org_a()), name),
        FeatureId::Scim => providers::draft(None, name, ProviderKind::Scim, json!({})),
        FeatureId::JwtAuth => providers::jwt(None, name, name),
        FeatureId::Oauth2Introspection => providers::draft(
            None,
            name,
            ProviderKind::Oauth2Introspection,
            json!({
                "endpoint": "https://idp.example.test/introspect", "client_id": "cid",
                "user_field": "sub", "team_field": "team",
            }),
        ),
        FeatureId::CustomSsoWebhook => providers::draft(
            None,
            name,
            ProviderKind::CustomSsoWebhook,
            json!({"url": "https://hook.example.test/sso"}),
        ),
        other => panic!("{other:?} is not gated through a provider"),
    }
}

fn claim(env: &providers::Env, value: &str) -> JwtKeyMappingDraft {
    JwtKeyMappingDraft {
        claim_name: "team".to_owned(),
        claim_value: value.to_owned(),
        key_id: ApiKeyId::new(env.a.key),
    }
}

async fn audit_rows(pool: &PgPool, action: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
        action
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

/// §8.17.14 (plan D24): the four write classes of the features whose write points P6 owns, run
/// as real writes with and without the license. Widening writes (create, enable) are refused
/// with `license_required` when unlicensed, narrowing ones (lower the role ceiling, delete)
/// succeed and are audited. A key allowlist and route ACL can only be written when a key is
/// created, so for those two only the create class has a write point.
#[tokio::test]
async fn gate_matrix_p6_owned_features() {
    let enable = ProviderPatch {
        enabled: Some(true),
        ..ProviderPatch::default()
    };
    let lower = ProviderPatch {
        max_role: Some(Role::Member),
        ..ProviderPatch::default()
    };
    bounded(async {
        let licensed = providers::setup("license_matrix_licensed").await;
        licensed.grant(&P6_FEATURES).await;
        for feature in PROVIDER_FEATURES {
            let name = |suffix: &str| format!("{}-{suffix}", feature.id());
            let off = ProviderDraft {
                enabled: false,
                ..provider_draft(&licensed, feature, &name("off"))
            };
            let off = licensed
                .admin
                .create(&licensed.root, off, &providers::idem())
                .await
                .unwrap();
            let on = licensed
                .admin
                .create(
                    &licensed.root,
                    provider_draft(&licensed, feature, &name("on")),
                    &providers::idem(),
                )
                .await
                .unwrap();
            let admin = &licensed.admin;
            assert_eq!(
                admin.update(&licensed.root, off, 1, enable.clone()).await,
                Ok(2)
            );
            assert_eq!(
                admin.update(&licensed.root, on, 1, lower.clone()).await,
                Ok(2)
            );
            assert_eq!(admin.delete(&licensed.root, on).await, Ok(()));
            assert_eq!(admin.delete(&licensed.root, off).await, Ok(()));
        }
        let jwt = providers::create(&licensed, providers::jwt(None, "mapped", "api-m")).await;
        let mapping = licensed
            .admin
            .create_jwt_key_mapping(
                &licensed.root,
                jwt,
                claim(&licensed, "eng"),
                &providers::idem(),
            )
            .await
            .unwrap();
        licensed
            .admin
            .delete_jwt_key_mapping(&licensed.root, mapping)
            .await
            .unwrap();
        assert_eq!(
            audit_rows(&licensed.pool, "license.gated_write_denied").await,
            0
        );
        assert_eq!(
            audit_rows(&licensed.pool, "license.gated_config_narrowed").await,
            0
        );
        licensed.close().await;
    })
    .await;
    bounded(async {
        let env = providers::setup("license_matrix_unlicensed").await;
        let license = env.grant(&P6_FEATURES).await;
        let mut existing = Vec::new();
        for feature in PROVIDER_FEATURES {
            let name = |suffix: &str| format!("{}-{suffix}", feature.id());
            let off = ProviderDraft {
                enabled: false,
                ..provider_draft(&env, feature, &name("off"))
            };
            let off = env
                .admin
                .create(&env.root, off, &providers::idem())
                .await
                .unwrap();
            let on = providers::create(&env, provider_draft(&env, feature, &name("on"))).await;
            existing.push((feature, off, on));
        }
        let jwt = providers::create(&env, providers::jwt(None, "mapped", "api-m")).await;
        let kept = env
            .admin
            .create_jwt_key_mapping(&env.root, jwt, claim(&env, "eng"), &providers::idem())
            .await
            .unwrap();
        env.revoke(license).await;

        for (feature, off, on) in existing {
            let fresh = provider_draft(&env, feature, &format!("{}-new", feature.id()));
            assert_eq!(
                env.admin.create(&env.root, fresh, &providers::idem()).await,
                Err(IdentityError::LicenseRequired { feature }),
                "create {feature:?}"
            );
            assert_eq!(
                env.admin.update(&env.root, off, 1, enable.clone()).await,
                Err(IdentityError::LicenseRequired { feature }),
                "enable {feature:?}"
            );
            assert_eq!(
                env.admin.update(&env.root, on, 1, lower.clone()).await,
                Ok(2),
                "narrow {feature:?}"
            );
            assert_eq!(
                env.admin.delete(&env.root, on).await,
                Ok(()),
                "delete {feature:?}"
            );
            assert_eq!(
                env.admin.delete(&env.root, off).await,
                Ok(()),
                "delete {feature:?}"
            );
        }
        assert_eq!(
            env.admin
                .create_jwt_key_mapping(&env.root, jwt, claim(&env, "ops"), &providers::idem())
                .await,
            Err(IdentityError::LicenseRequired {
                feature: FeatureId::JwtKeyMapping
            })
        );
        assert_eq!(
            env.admin.delete_jwt_key_mapping(&env.root, kept).await,
            Ok(())
        );
        assert_eq!(
            audit_rows(&env.pool, "license.gated_write_denied").await,
            13
        );
        assert_eq!(
            audit_rows(&env.pool, "license.gated_config_narrowed").await,
            19
        );
        env.close().await;
    })
    .await;
    bounded(async {
        let rig = NetRig::new("license_matrix_keys").await;
        let key_license = rig.grant(&["scoped_ip_allowlist", "key_route_acl"]).await;
        rig.create("licensed", Some(&["10.1.0.0/16"]), Some(&["/v1/chat/*"]))
            .await
            .unwrap();
        rig.revoke(key_license).await;
        assert!(matches!(
            rig.create("cidrs", Some(&["10.1.0.0/16"]), None).await,
            Err(KeyError::LicenseRequired {
                feature: FeatureId::ScopedIpAllowlist
            })
        ));
        assert!(matches!(
            rig.create("routes", None, Some(&["/v1/chat/*"])).await,
            Err(KeyError::LicenseRequired {
                feature: FeatureId::KeyRouteAcl
            })
        ));
        assert!(rig.create("plain", None, None).await.is_ok());
        assert_eq!(
            audit_rows(&rig.fx.h.pool, "license.gated_write_denied").await,
            2
        );
        rig.stop().await;
    })
    .await;
}

async fn alert_keys(env: &Env, alert_type: &str, want: usize) -> Vec<Option<String>> {
    let deadline = Instant::now() + POLL_DEADLINE;
    loop {
        let alerts = env.license_alerts(alert_type).await;
        if alerts.len() >= want {
            return alerts;
        }
        assert!(Instant::now() < deadline, "{alerts:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// §8.17.5: a `block_request` feature answers 403 `license_required` with its feature id, a
/// `skip_with_alert` one is skipped, and both are counted and alerted once per feature and scope
/// and hour.
#[tokio::test]
async fn runtime_block_and_skip_responses_and_dedup() {
    bounded(async {
        let env = setup("license_runtime_responses").await;
        let block = FeatureId::JwtAuth;
        let skip = FeatureId::PriorityReservation;

        for _ in 0..2 {
            assert_eq!(
                env.gate.runtime(block, "provider-a"),
                RuntimeDecision::Block
            );
        }
        assert_eq!(
            env.gate.runtime(block, "provider-b"),
            RuntimeDecision::Block
        );
        assert_eq!(env.counters.blocked_total(block), 3);
        let blocked = alert_keys(&env, "license_feature_blocked", 2).await;
        assert_eq!(blocked.len(), 2, "one alert per scope: {blocked:?}");

        for _ in 0..3 {
            assert_eq!(
                env.gate.runtime(skip, "model_group:g1"),
                RuntimeDecision::Skip
            );
        }
        assert_eq!(env.counters.skipped_total(skip), 3);
        assert_eq!(env.counters.blocked_total(skip), 0);
        alert_keys(&env, "license_feature_skipped", 1).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(env.license_alerts("license_feature_skipped").await.len(), 1);
        assert_eq!(env.license_alerts("license_feature_blocked").await.len(), 2);

        let error = AuthError::LicenseRequired { feature: block };
        assert_eq!(
            status_and_code(&AppError::Auth(error.clone())),
            (http::StatusCode::FORBIDDEN, "license_required")
        );
        let admin = AdminError::from(error);
        assert_eq!(
            (admin.status(), admin.code()),
            (http::StatusCode::FORBIDDEN, "license_required")
        );
        let body = to_bytes(admin.into_response().into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["details"]["feature_id"], "jwt_auth");

        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.features = vec!["jwt_auth", "priority_reservation"];
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(
            env.gate.runtime(block, "provider-a"),
            RuntimeDecision::Allowed
        );
        assert_eq!(
            env.gate.runtime(skip, "model_group:g1"),
            RuntimeDecision::Allowed
        );
        assert_eq!(env.counters.blocked_total(block), 3);
        assert_eq!(env.counters.skipped_total(skip), 3);
        env.close().await;
    })
    .await;
}

async fn credential_opens(s: &Stack) {
    let pools = &s.fx.h.pools;
    let kek = KekId("kek-l1".to_owned());
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let encoded = base64::engine::general_purpose::STANDARD.encode(*material);
    let ring = KeyRing::from_material(kek.clone(), SecretValue::new(encoded)).unwrap();
    PgKekStore::new(pools).initialize(&kek).await.unwrap();
    let service = CredentialService::new(
        PgCredentialRepo::new(pools),
        ring,
        Arc::new(PlaintextCache::new(Duration::from_secs(300), 100)),
    );
    let source = PgSnapshotSource::new(
        pools,
        SecretValue::new(s.fx.h.db.url()),
        format!("litellm-test-l1-{}", Ulid::new()),
    );
    let id = service
        .create(
            ConfigScope::Global,
            None,
            "l1-credential",
            CredentialKind::ApiKey,
            br#"{"api_key":"sk-l1-secret"}"#,
            Vec::new(),
            &kek,
        )
        .await
        .unwrap();
    let snapshot = source.load_full().await.unwrap();
    let row = snapshot
        .global
        .credentials
        .into_iter()
        .find(|r| r.id == id)
        .unwrap();
    let CredentialPayload::ApiKey(payload) = service.open(&row).await.unwrap() else {
        panic!("expected an api_key payload");
    };
    assert!(matches!(&payload.api_key, SecretField::Inline(v) if v.expose() == "sk-l1-secret"));
}

async fn ready_status(s: &Stack) -> http::StatusCode {
    let (writer, handle) = Readiness::new(
        ReadinessConfig {
            config_deadline: Duration::from_secs(120),
            probe_max_age: Duration::from_secs(15),
            loaded_keks: BTreeSet::new(),
        },
        Arc::new(s.fx.clock.clone()),
        s.running.handle.clone(),
    );
    writer.set_started();
    writer.set_postgres(PostgresHealth::Ok, s.fx.clock.now());
    writer.set_redis(RedisHealth::Up);
    let request = http::Request::builder()
        .uri("/health/ready")
        .body(axum::body::Body::empty())
        .unwrap();
    ops_router(handle).oneshot(request).await.unwrap().status()
}

async fn core_survives(condition: Condition) {
    let case = format!("l1_{}", format!("{condition:?}").to_lowercase());
    let state = core_http_survives(&format!("{case}_http"), condition, &P6_FEATURES).await;
    let want = if condition == Condition::Lapsed {
        "lapsed"
    } else {
        "community"
    };
    assert_eq!(state, want, "{condition:?}");

    let s = Stack::open(
        &case,
        Setup {
            team_policy: Some(policy(
                Some(monthly("0.06")),
                Some(rates(Some(100), Some(1_000_000), Some(5))),
            )),
            licensed: false,
            ..Setup::default()
        },
    )
    .await;
    s.licensing.apply(condition, &P6_FEATURES).await;
    assert_eq!(
        ready_status(&s).await,
        http::StatusCode::OK,
        "{condition:?}"
    );

    let p = s.principal().await;
    let ticket = s
        .service
        .admit(&p, AdmissionShape::CALL, s.plan(None))
        .await
        .unwrap();
    let refused = s
        .service
        .admit(&p, AdmissionShape::CALL, s.plan(None))
        .await
        .unwrap_err();
    assert!(
        matches!(refused, AdmissionFailure::BudgetExceeded { .. }),
        "{condition:?}: {refused:?}"
    );
    s.service.abandon(ticket).await;

    let before = audit_rows(&s.fx.h.pool, "key.create").await;
    s.fx.keys
        .create(
            &s.fx.member,
            request(s.fx.team, OwnerRef::User(s.fx.owner)),
            "l1-key",
            &body("l1-key"),
        )
        .await
        .unwrap();
    assert_eq!(audit_rows(&s.fx.h.pool, "key.create").await, before + 1);

    credential_opens(&s).await;
    s.close().await;
}

/// §11, §8.17.14 (L-1): virtual-key authentication and admission, the hard budget refusal, local
/// password sign-in, audit writes, credential decryption, `/health/ready` and the license view
/// work in community mode, after the grace period, with a revoked license and with a license
/// whose signature no longer verifies. The platform OIDC sign-in is the Keycloak case
/// `app::identity::sso` (live, skipped without Keycloak).
#[tokio::test]
async fn l1_core_capabilities_survive_every_license_state() {
    for condition in Condition::UNLICENSED {
        bounded(core_survives(condition)).await;
    }
}

async fn content_digest(pool: &PgPool) -> String {
    let d = sqlx::query!(
        r#"SELECT
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM users t) AS "users!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM memberships t) AS "memberships!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM api_keys t) AS "api_keys!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM identity_providers t) AS "providers!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM idp_role_mappings t) AS "mappings!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM jwt_key_mappings t) AS "jwt_mappings!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM scim_tokens t) AS "scim_tokens!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM scim_external_ids t) AS "scim_external_ids!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM scim_groups t) AS "scim_groups!",
            (SELECT coalesce(md5(string_agg(t::text, '|' ORDER BY t::text)), '') FROM scim_group_links t) AS "scim_group_links!""#
    )
    .fetch_one(pool)
    .await
    .unwrap();
    format!("{d:?}")
}

/// L-2: losing the license changes no stored identity data.
#[tokio::test]
async fn license_loss_never_mutates_data() {
    bounded(async {
        let env = providers::setup("license_loss_data").await;
        let license = env.grant(&P6_FEATURES).await;
        let scim = providers::create(
            &env,
            providers::draft(None, "dir", ProviderKind::Scim, json!({})),
        )
        .await;
        let saml = providers::create(&env, providers::saml(None, "corp-saml")).await;
        let org_oidc = providers::create(&env, providers::oidc(Some(env.org_a()), "org-oidc")).await;
        for provider in [saml, org_oidc] {
            env.admin
                .create_mapping(
                    &env.root,
                    provider,
                    MappingDraft {
                        match_: MappingMatch::Group("eng".to_owned()),
                        target: MappingTargetSpec::Org(env.org_a(), Role::OrgAdmin),
                        confirm_platform_role: false,
                    },
                    &providers::idem(),
                )
                .await
                .unwrap();
        }
        let jwt = providers::create(&env, providers::jwt(None, "mapped", "api-m")).await;
        env.admin
            .create_jwt_key_mapping(&env.root, jwt, claim(&env, "eng"), &providers::idem())
            .await
            .unwrap();
        sqlx::query!(
            "INSERT INTO scim_tokens (id, provider_id, token_hash, token_prefix, expires_at, created_by)
             VALUES ($1, $2, $3, 'abcd1234', now() + interval '1 day', 'test')",
            to_uuid(Ulid::new()),
            to_uuid(scim.ulid()),
            &Ulid::new().to_bytes().repeat(2)[..]
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO scim_external_ids (provider_id, resource_type, external_id, resource_id)
             VALUES ($1, 'User', 'ext-1', $2)",
            to_uuid(scim.ulid()),
            to_uuid(Ulid::new())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let group = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO scim_groups (id, provider_id, display_name) VALUES ($1, $2, 'eng')",
            group,
            to_uuid(scim.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO scim_group_links (provider_id, external_group, team_id, created_by)
             VALUES ($1, 'eng', $2, 'test')",
            to_uuid(scim.ulid()),
            to_uuid(env.a.team)
        )
        .execute(&env.pool)
        .await
        .unwrap();

        let before = content_digest(&env.pool).await;
        env.revoke(license).await;
        assert_eq!(content_digest(&env.pool).await, before);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn license_jobs_declare_their_names_schedules_and_roles() {
    bounded(async {
        let env = setup("license_job_declarations").await;
        let tick = LicenseClockTick {
            repo: env.repo.clone(),
        };
        let state = env.state_job();
        let usage = env.usage_job();

        assert_eq!(tick.name(), JobName(CLOCK_JOB));
        assert_eq!(
            tick.schedule(),
            Schedule::Every(Duration::from_secs(5 * 60))
        );
        assert!(!tick.admin_only(), "every role advances the license clock");

        assert_eq!(state.name(), JobName(STATE_JOB));
        assert_eq!(state.schedule(), Schedule::Every(Duration::from_secs(60)));
        assert!(!state.admin_only(), "every role records the state");

        assert_eq!(usage.name(), JobName(USAGE_JOB));
        assert!(matches!(usage.schedule(), Schedule::DailyAt(_)));
        assert!(usage.admin_only(), "only the admin role recounts usage");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn entering_grace_alerts_once_per_day() {
    bounded(async {
        let env = setup("license_job_grace").await;
        let spec = env.spec(env.pg_now().await - DAY).await;
        env.import(env.license(&spec)).await;
        let leader = env.elect(STATE_JOB, 1).await;
        let job = env.state_job();
        let mut t_eval = None;

        for _ in 0..2 {
            let evaluation = env.evaluator.evaluate_once().await.unwrap();
            assert_eq!(evaluation.state, LicenseState::Grace);
            t_eval = Some(evaluation.t_eval);
            job.run_once(&leader).await.unwrap();
        }

        let day = t_eval.unwrap().strftime("%Y-%m-%d").to_string();
        assert_eq!(
            env.license_alerts("license_grace").await,
            vec![Some(format!("license_grace:{day}"))]
        );
        assert_eq!(env.stored_state().await, "grace");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn over_limit_grace_alerts_through_the_state_record() {
    bounded(async {
        let env = setup("license_job_over_limit_alert").await;
        env.count_root_user().await;
        env.install_limits(json!({"max_users": 1})).await;
        env.user("a@example.test").await;
        let evaluation = env.evaluator.evaluate_once().await.unwrap();
        assert_eq!(evaluation.state, LicenseState::OverLimitGrace);
        let leader = env.elect(STATE_JOB, 1).await;

        env.state_job().run_once(&leader).await.unwrap();

        let day = evaluation.t_eval.strftime("%Y-%m-%d").to_string();
        assert!(
            env.license_alerts("license_over_limit")
                .await
                .contains(&Some(format!("license_over_limit:{day}")))
        );
        assert_eq!(env.stored_state().await, "over_limit_grace");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_removed_license_is_restored_by_importing_it_again() {
    bounded(async {
        let env = setup("license_import_restore").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        let envelope = vec![env.license(&spec)];
        env.service
            .import(&env.root, &envelope, "restore-1")
            .await
            .unwrap();
        env.service.remove(&env.root, spec.id).await.unwrap();

        let again = env
            .service
            .import(&env.root, &envelope, "restore-2")
            .await
            .unwrap();

        assert_eq!(again.licenses, vec![(spec.id, ImportStatus::Restored)]);
        assert_eq!(env.license_rows().await, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn revocations_return_the_stored_list_to_readers_only() {
    bounded(async {
        let env = setup("license_revocations_read").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        assert_eq!(env.service.revocations(&env.root).await, Ok(None));
        env.import(env.srl(7, &[spec.id])).await;

        let stored = env.service.revocations(&env.root).await.unwrap().unwrap();

        assert_eq!(stored.sequence, 7);
        assert_eq!(
            stored
                .revoked
                .iter()
                .map(|r| r.license_id)
                .collect::<Vec<_>>(),
            vec![spec.id]
        );
        let outsider = session(
            UserId::new(Ulid::new()),
            at(Role::Member, RoleScope::Org(OrgId::new(Ulid::new()))),
        );
        assert_eq!(
            env.service.revocations(&outsider).await,
            Err(LicenseError::Forbidden)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_revocation_list_with_a_bad_signature_is_rejected_and_audited() {
    bounded(async {
        let env = setup("license_srl_bad_signature").await;
        let tampered = flip_signature_char(&env.srl(1, &[]));

        let rejected = env.service.import_srl(&env.root, &tampered).await;

        assert_eq!(
            rejected,
            Err(LicenseError::Rejected(LicenseRejection::BadSignature))
        );
        assert_eq!(env.audit_count("license.rejected").await, 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stored_revocation_list_that_does_not_verify_is_ignored() {
    bounded(async {
        let env = setup("license_srl_unverifiable").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        env.import(env.license(&spec)).await;
        let mut inputs = env.repo.load_inputs().await.unwrap();
        inputs.srl = Some(flip_signature_char(&env.srl(1, &[spec.id])));
        let repo = ScriptedRepo {
            inner: env.repo.clone(),
            inputs,
            fail: Arc::new(AtomicBool::new(false)),
            loads: Arc::new(AtomicUsize::new(0)),
            fail_writes: Arc::new(AtomicBool::new(false)),
        };
        let (_handle, writer) = LicenseHandle::new();
        let evaluator = LicenseEvaluator::new(
            repo,
            Ed25519Verifier::new(env.keys.trusted().unwrap()),
            writer,
        );

        let evaluation = evaluator.evaluate_once().await.unwrap();

        assert_eq!(evaluation.state, LicenseState::Valid);
        assert_eq!(evaluation.effective_license, Some(spec.id));
        env.close().await;
    })
    .await;
}

async fn repo_whose_audit_writes_fail(env: &Env) -> (ScriptedRepo, Arc<AtomicBool>) {
    let fail_writes = Arc::new(AtomicBool::new(true));
    let repo = ScriptedRepo {
        inner: env.repo.clone(),
        inputs: env.repo.load_inputs().await.unwrap(),
        fail: Arc::new(AtomicBool::new(false)),
        loads: Arc::new(AtomicUsize::new(0)),
        fail_writes: Arc::clone(&fail_writes),
    };
    (repo, fail_writes)
}

#[tokio::test]
async fn a_denied_write_stays_denied_when_its_audit_cannot_be_written() {
    bounded(async {
        let env = setup("license_gate_audit_failure").await;
        let (repo, _) = repo_whose_audit_writes_fail(&env).await;
        let gate = Gate::new(
            env.handle.clone(),
            repo,
            UlidGen,
            Arc::new(GateCounters::default()),
        );
        let ip = FeatureId::ScopedIpAllowlist;

        let denied = gate
            .check_write(
                &env.root,
                ip,
                None,
                Some(&cidrs(&["10.0.0.0/8"])),
                &object("t1"),
            )
            .await;

        assert_eq!(denied, Err(LicenseError::LicenseRequired { feature: ip }));
        assert_eq!(env.audit_count("license.gated_write_denied").await, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_runtime_alert_neither_changes_the_decision_nor_is_retried_within_the_hour() {
    bounded(async {
        let env = setup("license_runtime_alert_failure").await;
        let (repo, fail_writes) = repo_whose_audit_writes_fail(&env).await;
        let counters = Arc::new(GateCounters::default());
        let gate = Gate::new(env.handle.clone(), repo, UlidGen, Arc::clone(&counters));
        let block = FeatureId::JwtAuth;

        assert_eq!(gate.runtime(block, "provider-a"), RuntimeDecision::Block);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            env.license_alerts("license_feature_blocked")
                .await
                .is_empty()
        );

        fail_writes.store(false, Ordering::SeqCst);
        assert_eq!(gate.runtime(block, "provider-a"), RuntimeDecision::Block);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(counters.blocked_total(block), 2);
        assert!(
            env.license_alerts("license_feature_blocked")
                .await
                .is_empty(),
            "a failed alert is not retried before its entry expires"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_rejected_import_is_still_reported_when_its_audit_cannot_be_written() {
    bounded(async {
        let env = setup("license_reject_audit_failure").await;
        let (repo, _) = repo_whose_audit_writes_fail(&env).await;
        let service = LicenseService::new(
            repo,
            Ed25519Verifier::new(env.keys.trusted().unwrap()),
            env.handle.clone(),
            Arc::new(GateCounters::default()),
            UlidGen,
        );
        let spec = env.spec(env.pg_now().await + DAY * 100).await;

        let rejected = service
            .import(
                &env.root,
                &[flip_signature_char(&env.license(&spec))],
                "ra1",
            )
            .await;

        assert_eq!(
            rejected,
            Err(LicenseError::Rejected(LicenseRejection::BadSignature))
        );
        assert_eq!(env.audit_count("license.rejected").await, 0);
        env.close().await;
    })
    .await;
}

struct FixedSource(Vec<GatedConfigEntry>);

impl GatedConfigSource for FixedSource {
    async fn gated_configs(
        &self,
        _org: Option<OrgId>,
    ) -> Result<Vec<GatedConfigEntry>, LicenseError> {
        Ok(self.0.clone())
    }
}

fn gated_entry(owner_org: Option<OrgId>, id: &str) -> GatedConfigEntry {
    GatedConfigEntry {
        feature: FeatureId::ScopedIpAllowlist,
        owner_org,
        object_kind: "organization",
        object_id: id.to_owned(),
        summary: String::new(),
    }
}

#[tokio::test]
async fn gated_configs_of_both_sources_are_listed_and_org_admins_see_only_their_own() {
    bounded(async {
        let env = setup("license_gated_two_sources").await;
        let (org_a, org_b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
        let sources = (
            FixedSource(vec![
                gated_entry(None, "platform"),
                gated_entry(Some(org_a), "a"),
            ]),
            FixedSource(vec![gated_entry(Some(org_b), "b")]),
        );
        let service = LicenseService::new(
            env.repo.clone(),
            Ed25519Verifier::new(env.keys.trusted().unwrap()),
            env.handle.clone(),
            Arc::new(GateCounters::default()),
            UlidGen,
        );
        let api = LicenseApi::new(Arc::new(service), sources);
        let ids = |entries: Vec<GatedConfigEntry>| -> Vec<String> {
            entries.into_iter().map(|e| e.object_id).collect()
        };

        let platform = api.gated_configs(&env.root, None).await.unwrap();
        assert_eq!(ids(platform), ["platform", "a", "b"]);

        let org_admin = session(
            UserId::new(Ulid::new()),
            at(Role::OrgAdmin, RoleScope::Org(org_a)),
        );
        let own = api.gated_configs(&org_admin, None).await.unwrap();
        assert_eq!(ids(own), ["a"]);

        let outsider = session(
            UserId::new(Ulid::new()),
            at(Role::Member, RoleScope::Org(org_a)),
        );
        assert_eq!(
            api.gated_configs(&outsider, None).await,
            Err(LicenseError::Forbidden)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_who_also_holds_other_scopes_lists_only_their_own_org() {
    bounded(async {
        let env = setup("license_gated_mixed_scopes").await;
        let (org_a, org_b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
        let sources = (
            FixedSource(vec![
                gated_entry(None, "platform"),
                gated_entry(Some(org_a), "a"),
            ]),
            FixedSource(vec![gated_entry(Some(org_b), "b")]),
        );
        let service = LicenseService::new(
            env.repo.clone(),
            Ed25519Verifier::new(env.keys.trusted().unwrap()),
            env.handle.clone(),
            Arc::new(GateCounters::default()),
            UlidGen,
        );
        let api = LicenseApi::new(Arc::new(service), sources);
        let mixed = session(
            UserId::new(Ulid::new()),
            vec![
                RoleGrant {
                    role: Role::BillingAdmin,
                    scope: RoleScope::Platform,
                },
                RoleGrant {
                    role: Role::Member,
                    scope: RoleScope::Team(TeamId::new(Ulid::new())),
                },
                RoleGrant {
                    role: Role::OrgAdmin,
                    scope: RoleScope::Org(org_a),
                },
            ],
        );

        let listed: Vec<String> = api
            .gated_configs(&mixed, None)
            .await
            .unwrap()
            .into_iter()
            .map(|entry| entry.object_id)
            .collect();
        assert!(listed.contains(&"a".to_owned()), "{listed:?}");
        assert!(!listed.contains(&"b".to_owned()), "{listed:?}");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn recording_a_state_change_logs_both_states() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let env = setup("license_job_state_log").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();
        let leader = env.elect(STATE_JOB, 1).await;

        env.state_job().run_once(&leader).await.unwrap();

        let text = logs.text();
        assert!(text.contains("license_state_recorded"), "{text}");
        assert!(
            text.contains("community") && text.contains("valid"),
            "{text}"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_a_global_invalidation_triggers_an_evaluation() {
    bounded(async {
        let env = setup("license_run_invalidation_scope").await;
        let spec = env.spec(env.pg_now().await + DAY * 100).await;
        env.import(env.license(&spec)).await;
        let org = OrgId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(org.ulid()),
            "scope-org"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let source = PgSnapshotSource::new(
            &env.pools,
            SecretValue::new(env.db.url()),
            format!("litellm-test-license-scope-{}", Ulid::new()),
        );
        let (mut reloader, snapshot) = Reloader::new(
            source,
            PgCatalogStore::new(&env.pools, Arc::new(UlidGen)),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        let shutdown = CancellationToken::new();
        let reload = tokio::spawn(reloader.run(shutdown.clone()));

        let loads = Arc::new(AtomicUsize::new(0));
        let repo = ScriptedRepo {
            inner: env.repo.clone(),
            inputs: env.repo.load_inputs().await.unwrap(),
            fail: Arc::new(AtomicBool::new(false)),
            loads: Arc::clone(&loads),
            fail_writes: Arc::new(AtomicBool::new(false)),
        };
        let (_handle, writer) = LicenseHandle::new();
        let evaluator = Arc::new(LicenseEvaluator::new(
            repo,
            Ed25519Verifier::new(env.keys.trusted().unwrap()),
            writer,
        ));
        let run = tokio::spawn({
            let evaluator = Arc::clone(&evaluator);
            let snapshot = snapshot.clone();
            let shutdown = shutdown.clone();
            async move { evaluator.run(snapshot, shutdown).await }
        });
        wait_for_loads(&loads, 1).await;
        let mut invalidations = snapshot.subscribe_invalidations();
        invalidations.mark_unchanged();

        let mut tx = env.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE organizations SET name = $2 WHERE id = $1",
            to_uuid(org.ulid()),
            "scope-org-renamed"
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Org(org)).await.unwrap();
        tx.commit().await.unwrap();
        tokio::time::timeout(Duration::from_secs(10), invalidations.changed())
            .await
            .expect("the organization change was not published")
            .unwrap();
        assert!(matches!(
            invalidations.borrow().scope,
            InvalidationScope::Orgs(_)
        ));
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let mut tx = env.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        wait_for_loads(&loads, 2).await;

        shutdown.cancel();
        reload.await.unwrap();
        run.await.unwrap();
        env.close().await;
    })
    .await;
}

/// The `[ENT]` rows of A.3.12 that have a licensed feature: projects and project quotas, key
/// management enhancements, route checks, the email event destinations and UI customization.
/// Deny-new-config features refuse a create without a license and allow it with one; skip
/// features are skipped (with an alert) without a license and run with one.
#[tokio::test]
async fn enterprise_capability_rows_are_refused_or_skipped_unlicensed_and_served_licensed() {
    bounded(async {
        let env = setup("license_enterprise_rows").await;
        let deny: [(&str, FeatureId, GatedConfig); 5] = [
            (
                "projects and project model quota",
                FeatureId::Projects,
                GatedConfig::Count(5),
            ),
            (
                "internal user / key enhancement: enforced params",
                FeatureId::EnforcedParams,
                GatedConfig::Mounts(["chat".to_owned()].into()),
            ),
            (
                "internal user / key enhancement: key duration",
                FeatureId::KeyDurationPolicy,
                GatedConfig::DurationCap(Some(3600)),
            ),
            (
                "route checks: key route acl",
                FeatureId::KeyRouteAcl,
                GatedConfig::Routes(["/v1/chat/completions".to_owned()].into()),
            ),
            (
                "route checks: passthrough route acl",
                FeatureId::PassthroughRouteAcl,
                GatedConfig::Routes(["/anthropic".to_owned()].into()),
            ),
        ];
        let skip: [(&str, FeatureId); 5] = [
            ("email event settings: branding", FeatureId::EmailBranding),
            (
                "email event settings: sendgrid",
                FeatureId::AlertEmailSendgrid,
            ),
            ("email event settings: resend", FeatureId::AlertEmailResend),
            ("UI CRUD: ui customization", FeatureId::UiCustomization),
            (
                "route checks: custom public routes",
                FeatureId::CustomPublicRoutes,
            ),
        ];
        for (row, feature, config) in &deny {
            let refused = env
                .gate
                .check_write(&env.root, *feature, None, Some(config), &object("ent"))
                .await;
            assert_eq!(
                refused,
                Err(LicenseError::LicenseRequired { feature: *feature }),
                "{row}"
            );
        }
        for (row, feature) in &skip {
            assert_eq!(
                env.gate.runtime(*feature, row),
                RuntimeDecision::Skip,
                "{row}"
            );
        }

        let mut spec = env.spec(env.pg_now().await + DAY * 100).await;
        spec.features = vec![
            "projects",
            "enforced_params",
            "key_duration_policy",
            "key_route_acl",
            "passthrough_route_acl",
            "email_branding",
            "alert.email_sendgrid",
            "alert.email_resend",
            "ui_customization",
            "custom_public_routes",
        ];
        env.import(env.license(&spec)).await;
        env.evaluator.evaluate_once().await.unwrap();
        for (row, feature, config) in &deny {
            let created = env
                .gate
                .check_write(&env.root, *feature, None, Some(config), &object("ent"))
                .await;
            assert_eq!(created, Ok(WriteClass::Create), "{row}");
        }
        for (row, feature) in &skip {
            assert_eq!(
                env.gate.runtime(*feature, row),
                RuntimeDecision::Allowed,
                "{row}"
            );
        }
        env.close().await;
    })
    .await;
}
