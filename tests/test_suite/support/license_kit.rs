//! A real license machinery over one test database (plan Task 30): licenses signed with the test
//! keys, imported through `LicenseService`, evaluated by `LicenseEvaluator` and read through the
//! same `Gate` the services use. Conditions are produced by real imports and edits of the stored
//! rows, never by writing an evaluation.

use std::sync::Arc;

use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::license::{
    Gate, GateCounters, LicenseEvaluator, LicenseHandle, LicenseService, RuntimeGate,
};
use litellm_domain::ids::LicenseId;
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_license_signer::{sign_license, sign_srl};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::license_keys::TestKeys;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

const DAY: SignedDuration = SignedDuration::from_hours(24);

/// The license situations whose effect on the core is pinned (§8.17.14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Condition {
    Community,
    Lapsed,
    Revoked,
    BadSignature,
}

impl Condition {
    pub(crate) const UNLICENSED: [Condition; 4] = [
        Condition::Community,
        Condition::Lapsed,
        Condition::Revoked,
        Condition::BadSignature,
    ];
}

pub(crate) struct LicenseKit {
    keys: TestKeys,
    pool: PgPool,
    root: Actor,
    handle: LicenseHandle,
    counters: Arc<GateCounters>,
    repo: PgLicenseRepo,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
    service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
}

impl LicenseKit {
    pub(crate) fn new(pools: &PgPools, pool: &PgPool, root: Actor) -> LicenseKit {
        let keys = TestKeys::load().unwrap();
        let repo = PgLicenseRepo::new(pools, Arc::new(UlidGen));
        let (handle, writer) = LicenseHandle::new();
        let counters = Arc::new(GateCounters::default());
        let verifier = || Ed25519Verifier::new(keys.trusted().unwrap());
        LicenseKit {
            evaluator: LicenseEvaluator::new(repo.clone(), verifier(), writer),
            service: LicenseService::new(
                repo.clone(),
                verifier(),
                handle.clone(),
                Arc::clone(&counters),
                UlidGen,
            ),
            keys,
            pool: pool.clone(),
            root,
            handle,
            counters,
            repo,
        }
    }

    pub(crate) fn counters(&self) -> &Arc<GateCounters> {
        &self.counters
    }

    pub(crate) fn gate(&self) -> Gate<PgLicenseRepo, UlidGen> {
        Gate::new(
            self.handle.clone(),
            self.repo.clone(),
            UlidGen,
            Arc::clone(&self.counters),
        )
    }

    pub(crate) fn runtime_gate(&self) -> Arc<dyn RuntimeGate> {
        Arc::new(self.gate())
    }

    pub(crate) fn applier(&self) -> Applier<'_> {
        Applier {
            keys: &self.keys,
            pool: &self.pool,
            root: &self.root,
            service: &self.service,
            evaluator: &self.evaluator,
        }
    }

    /// Imports a license of `features` valid for another 100 days and publishes the evaluation.
    pub(crate) async fn grant(&self, features: &[&str]) -> LicenseId {
        self.applier().grant(features).await
    }

    /// Brings the database to `condition` for a license of `features`.
    pub(crate) async fn apply(&self, condition: Condition, features: &[&str]) {
        self.applier().apply(condition, features).await;
    }
}

/// The pieces a condition is produced with, borrowed from whichever rig owns them.
pub(crate) struct Applier<'a> {
    pub(crate) keys: &'a TestKeys,
    pub(crate) pool: &'a PgPool,
    pub(crate) root: &'a Actor,
    pub(crate) service: &'a LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
    pub(crate) evaluator: &'a LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
}

impl Applier<'_> {
    async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(self.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    fn license(
        &self,
        id: LicenseId,
        features: &[&str],
        now: Timestamp,
        expires_in: SignedDuration,
    ) -> Vec<u8> {
        let key = self.keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": id.to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - DAY).to_string(),
            "not_before": (now - DAY * 200).to_string(),
            "expires_at": (now + expires_in).to_string(),
            "grace_days": 14,
            "features": features,
            "limits": json!({}),
        }))
        .unwrap();
        sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap()
    }

    fn srl(&self, revoked: LicenseId) -> Vec<u8> {
        let key = self.keys.key("srl-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "srl_id": "srl-1",
            "sequence": 1,
            "issued_at": "2026-01-01T00:00:00Z",
            "revoked": [{
                "license_id": revoked.to_string(),
                "revoked_at": "2026-01-01T00:00:00Z",
                "reason": "test",
            }],
        }))
        .unwrap();
        sign_srl(&payload, &key.signer(), &key.trusted_key()).unwrap()
    }

    async fn import(&self, envelope: Vec<u8>) {
        self.service
            .import(self.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
    }

    pub(crate) async fn grant(&self, features: &[&str]) -> LicenseId {
        self.put(features, 100 * DAY).await
    }

    async fn put(&self, features: &[&str], expires_in: SignedDuration) -> LicenseId {
        let id = LicenseId::new(Ulid::new());
        let now = self.pg_now().await;
        self.import(self.license(id, features, now, expires_in))
            .await;
        self.evaluator.evaluate_once().await.unwrap();
        id
    }

    /// Imports a signed revocation of `id` and publishes the evaluation.
    pub(crate) async fn revoke(&self, id: LicenseId) {
        self.import(self.srl(id)).await;
        self.evaluator.evaluate_once().await.unwrap();
    }

    /// Brings the database to `condition` for a license of `features`.
    pub(crate) async fn apply(&self, condition: Condition, features: &[&str]) {
        match condition {
            Condition::Community => {
                self.evaluator.evaluate_once().await.unwrap();
            }
            Condition::Lapsed => {
                self.put(features, -(30 * DAY)).await;
            }
            Condition::Revoked => {
                let id = self.grant(features).await;
                self.revoke(id).await;
            }
            Condition::BadSignature => {
                let id = LicenseId::new(Ulid::new());
                let now = self.pg_now().await;
                let envelope = self.license(id, features, now, 100 * DAY);
                self.import(envelope.clone()).await;
                sqlx::query!(
                    "UPDATE licenses SET envelope = $2 WHERE id = $1",
                    to_uuid(id.ulid()),
                    flip_signature_char(&envelope)
                )
                .execute(self.pool)
                .await
                .unwrap();
                self.evaluator.evaluate_once().await.unwrap();
            }
        }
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
