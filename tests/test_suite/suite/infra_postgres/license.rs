use std::sync::Arc;
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_domain::ids::{EventId, InstanceId, LicenseId};
use litellm_domain::license::clock::is_rollback;
use litellm_domain::state::license::LicenseState;
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros, ts_to_micros};
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_license_signer::{sign_license, sign_srl};
use litellm_ports::config::{ConfigNotification, ConfigScope, NOTIFY_CHANNEL};
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::license::{
    LicenseAlert, LicenseImport, LicenseRepo, LicenseRepoError, LicenseVerifier, NewLicenseRow,
    NewSrlRow, RecordOutcome, SrlImport, StateRecord, UsageDrift,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use sqlx::postgres::PgListener;
use ulid::Ulid;

use super::bounded;
use crate::support::wait_for_lock_waiters;

const CLOCK_JOB: JobName = JobName("license_clock_tick");
const STATE_JOB: JobName = JobName("license_state_record");
const USAGE_JOB: JobName = JobName("license_usage_reconcile");

struct Harness {
    _db: TestDb,
    url: String,
    pool: PgPool,
    pools: PgPools,
    repo: PgLicenseRepo,
    keys: TestKeys,
    verifier: Ed25519Verifier,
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
        application_name: "litellm-test-license".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let repo = PgLicenseRepo::new(&pools, Arc::new(UlidGen));
    let keys = TestKeys::load().unwrap();
    let verifier = Ed25519Verifier::new(keys.trusted().unwrap());
    Harness {
        url: db.url(),
        _db: db,
        pool,
        pools,
        repo,
        keys,
        verifier,
    }
}

fn admin() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::User,
        actor_id: "01JGZ00000000000000000ADMN".to_owned(),
    }
}

fn lease(job: JobName, epoch: u64) -> LeaderLease {
    LeaderLease {
        job,
        epoch: LeaderEpoch(epoch),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

impl Harness {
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

    /// A license envelope signed by `lic-test-a` and verified like the server does.
    fn license(&self, id: LicenseId, issued_at: Timestamp) -> NewLicenseRow {
        let key = self.keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": id.to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": issued_at.to_string(),
            "not_before": issued_at.to_string(),
            "expires_at": (issued_at + SignedDuration::from_hours(24 * 365)).to_string(),
            "features": ["scim"],
            "limits": {"max_users": 10},
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        let verified = self.verifier.verify_license(&envelope).unwrap();
        NewLicenseRow {
            id: verified.parsed.license_id,
            envelope,
            envelope_sha256: verified.envelope_sha256,
            key_id: verified.key_id,
            licensee_name: verified.parsed.licensee_name,
            issued_at: verified.parsed.issued_at,
            not_before: verified.parsed.not_before,
            expires_at: verified.parsed.expires_at,
            features: vec!["scim".to_owned()],
        }
    }

    fn srl(&self, sequence: u64) -> NewSrlRow {
        let key = self.keys.key("srl-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "srl_id": format!("srl-{sequence}"),
            "sequence": sequence,
            "issued_at": "2026-03-01T00:00:00Z",
            "revoked": [],
        }))
        .unwrap();
        let envelope = sign_srl(&payload, &key.signer(), &key.trusted_key()).unwrap();
        let verified = self.verifier.verify_srl(&envelope).unwrap();
        NewSrlRow {
            envelope,
            srl_id: verified.parsed.srl_id,
            sequence: verified.parsed.sequence,
            issued_at: verified.parsed.issued_at,
        }
    }

    async fn global_revision(&self) -> i64 {
        sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    /// `(target_id, details)` of every audit row with `action`, oldest first.
    async fn audits(&self, action: &str) -> Vec<(String, Value)> {
        sqlx::query!(
            "SELECT target_id, details FROM audit_log WHERE action = $1 ORDER BY at, id",
            action
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| (r.target_id, r.details))
        .collect()
    }

    async fn admin_audit_events(&self, action: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox
               WHERE kind = 'admin_audit' AND metadata->>'action' = $1"#,
            action
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    /// `(metadata, dedup_key)` of the `license` outbox events with `alert_type`.
    async fn license_alerts(&self, alert_type: &str) -> Vec<(Value, Option<String>)> {
        sqlx::query!(
            "SELECT metadata, dedup_key FROM event_outbox
             WHERE kind = 'license' AND metadata->>'alert_type' = $1 ORDER BY created_seq",
            alert_type
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| (r.metadata, r.dedup_key))
        .collect()
    }

    async fn elect(&self, job: JobName, epoch: u64) -> LeaderLease {
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)",
            job.0,
            i64::try_from(epoch).unwrap()
        )
        .execute(&self.pool)
        .await
        .unwrap();
        lease(job, epoch)
    }

    async fn clock_row(&self) -> (i64, Option<i64>) {
        let r = sqlx::query!(
            r#"SELECT (extract(epoch from high_water_at) * 1000000)::bigint AS "high!",
                      (extract(epoch from rollback_detected_at) * 1000000)::bigint AS detected
               FROM license_clock"#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (r.high, r.detected)
    }

    async fn state_row(&self) -> (String, Option<uuid::Uuid>, Option<i64>) {
        let r = sqlx::query!(
            r#"SELECT state, effective_license_id,
                      (extract(epoch from t_eval) * 1000000)::bigint AS t_eval
               FROM license_state"#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (r.state, r.effective_license_id, r.t_eval)
    }

    async fn usage(&self, name: &str) -> i64 {
        sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = $1", name)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn insert_user(&self, status: &str, deleted: bool) -> uuid::Uuid {
        let id = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email, status, deleted_at)
             VALUES ($1, $2, $3, CASE WHEN $4 THEN now() END)",
            id,
            format!("{}@example.invalid", Ulid::new()),
            status,
            deleted
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn link_identity(&self, user: uuid::Uuid, provider: uuid::Uuid, channel: &str) {
        sqlx::query!(
            "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
             VALUES ($1, $2, $3, $4, $5, 'test')",
            to_uuid(Ulid::new()),
            user,
            provider,
            Ulid::new().to_string(),
            channel
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn insert_provider(&self) -> uuid::Uuid {
        let id = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO identity_providers (id, name, kind, config, max_role)
             VALUES ($1, 'idp', 'oidc', '{}', 'member')",
            id
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn insert_org(&self, is_system: bool, deleted: bool) -> uuid::Uuid {
        let id = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO organizations (id, name, is_system, deleted_at)
             VALUES ($1, $2, $3, CASE WHEN $4 THEN now() END)",
            id,
            Ulid::new().to_string(),
            is_system,
            deleted
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn insert_team(&self, org: uuid::Uuid, is_system: bool, deleted: bool) {
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name, is_system, deleted_at)
             VALUES ($1, $2, $3, $4, CASE WHEN $5 THEN now() END)",
            to_uuid(Ulid::new()),
            org,
            Ulid::new().to_string(),
            is_system,
            deleted
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn import_is_idempotent_by_hash_and_bumps_global_revision() {
    bounded(async {
        let h = harness("license_import_idempotent").await;
        let mut listener = PgListener::connect(&h.url).await.unwrap();
        listener.listen(NOTIFY_CHANNEL).await.unwrap();
        let before = h.global_revision().await;
        let row = h.license(LicenseId::new(Ulid::new()), h.pg_now().await);

        assert_eq!(
            h.repo.import_license(&admin(), None, &row).await.unwrap(),
            LicenseImport::Inserted
        );
        assert_eq!(
            h.repo.import_license(&admin(), None, &row).await,
            Err(LicenseRepoError::Duplicate)
        );

        assert_eq!(h.global_revision().await, before + 1);
        let notified = tokio::time::timeout(Duration::from_secs(5), listener.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ConfigNotification::from_payload(notified.payload()).unwrap(),
            ConfigNotification {
                scope: ConfigScope::Global,
                revision: u64::try_from(before + 1).unwrap(),
            }
        );
        let audits = h.audits("license.imported").await;
        assert_eq!(audits.len(), 1);
        let (target, details) = &audits[0];
        assert_eq!(target, &row.id.to_string());
        assert_eq!(details["envelope_sha256"], hex::encode(row.envelope_sha256));
        let envelope: Value = serde_json::from_slice(&row.envelope).unwrap();
        let details_text = details.to_string();
        for field in ["payload", "signature"] {
            assert!(!details_text.contains(envelope[field].as_str().unwrap()));
        }
        assert_eq!(h.admin_audit_events("license.imported").await, 1);

        let stored = sqlx::query!(
            "SELECT id, envelope, imported_by FROM licenses WHERE envelope_sha256 = $1",
            row.envelope_sha256.as_slice()
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(stored.id, uuid::Uuid::from_bytes(row.id.ulid().to_bytes()));
        assert_eq!(stored.envelope, row.envelope);
        assert_eq!(stored.imported_by, admin().actor_id);
        let inputs = h.repo.load_inputs().await.unwrap();
        assert_eq!(inputs.licenses.len(), 1);
        assert_eq!(inputs.licenses[0].id, row.id);
        assert_eq!(inputs.licenses[0].envelope, row.envelope);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn reimport_restores_removed_envelope_and_rejects_id_conflict() {
    bounded(async {
        let h = harness("license_restore_conflict").await;
        let id = LicenseId::new(Ulid::new());
        let now = h.pg_now().await;
        let row = h.license(id, now);
        h.repo.import_license(&admin(), None, &row).await.unwrap();
        h.repo.remove_license(&admin(), id).await.unwrap();
        assert!(h.repo.load_inputs().await.unwrap().licenses.is_empty());
        let before_restore = h.global_revision().await;

        assert_eq!(
            h.repo.import_license(&admin(), None, &row).await.unwrap(),
            LicenseImport::Restored
        );
        assert_eq!(h.global_revision().await, before_restore + 1);
        let live = h.repo.load_inputs().await.unwrap().licenses;
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].id, id);
        let removed = sqlx::query!(
            "SELECT removed_at IS NULL AS \"live!\", removed_by FROM licenses WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert!(removed.live);
        assert_eq!(removed.removed_by, None);
        let imported = h.audits("license.imported").await;
        assert_eq!(imported.len(), 2);
        assert_eq!(imported[1].1["restored"], json!(true));
        assert_eq!(imported[0].1["restored"], json!(false));

        let forged = h.license(id, now + SignedDuration::from_secs(1));
        assert_ne!(forged.envelope_sha256, row.envelope_sha256);
        let before_conflict = h.global_revision().await;
        assert_eq!(
            h.repo.import_license(&admin(), None, &forged).await,
            Err(LicenseRepoError::IdConflict { id })
        );
        assert_eq!(h.global_revision().await, before_conflict);
        let rejected = h.audits("license.rejected").await;
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].1["reason"], "license_id_conflict");
        assert_eq!(rejected[0].1["license_id"], id.to_string());
        assert_eq!(
            rejected[0].1["envelope_sha256"],
            hex::encode(forged.envelope_sha256)
        );
        let live = h.repo.load_inputs().await.unwrap().licenses;
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].envelope, row.envelope);
        h.close().await;
    })
    .await;
}

impl Harness {
    /// Imports `offered` while a concurrent transaction that inserted `committed` is still
    /// open, so the import misses it, blocks on the unique index and loses the race.
    async fn import_racing(
        &self,
        committed: &NewLicenseRow,
        offered: &NewLicenseRow,
    ) -> Result<LicenseImport, LicenseRepoError> {
        let mut tx = self.pool.begin().await.unwrap();
        sqlx::query!(
            "INSERT INTO licenses (id, envelope, envelope_sha256, key_id, licensee_name, issued_at,
                                   not_before, expires_at, features, imported_by)
             VALUES ($1, $2, $3, $4, $5, now(), now(), now() + interval '1 year', $6, 'racer')",
            to_uuid(committed.id.ulid()),
            committed.envelope,
            committed.envelope_sha256.as_slice(),
            committed.key_id,
            committed.licensee_name,
            &committed.features
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        let repo = self.repo.clone();
        let offered = offered.clone();
        let import =
            tokio::spawn(async move { repo.import_license(&admin(), None, &offered).await });
        wait_for_lock_waiters(&self.pool, 1).await;
        tx.commit().await.unwrap();
        import.await.unwrap()
    }
}

#[tokio::test]
async fn import_losing_an_insert_race_is_a_conflict_or_duplicate() {
    bounded(async {
        let h = harness("license_import_race").await;
        let id = LicenseId::new(Ulid::new());
        let now = h.pg_now().await;
        let committed = h.license(id, now);
        let forged = h.license(id, now + SignedDuration::from_secs(1));
        let before = h.global_revision().await;

        assert_eq!(
            h.import_racing(&committed, &forged).await,
            Err(LicenseRepoError::IdConflict { id })
        );
        let rejected = h.audits("license.rejected").await;
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].1["reason"], "license_id_conflict");
        assert_eq!(
            rejected[0].1["envelope_sha256"],
            hex::encode(forged.envelope_sha256)
        );

        let other = h.license(LicenseId::new(Ulid::new()), now);
        assert_eq!(
            h.import_racing(&other, &other).await,
            Err(LicenseRepoError::Duplicate)
        );
        assert_eq!(h.audits("license.rejected").await.len(), 1);
        assert!(h.audits("license.imported").await.is_empty());
        assert_eq!(h.global_revision().await, before);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn srl_sequence_only_increases() {
    bounded(async {
        let h = harness("license_srl_sequence").await;
        let before = h.global_revision().await;
        assert_eq!(
            h.repo.import_srl(&admin(), None, &h.srl(5)).await,
            Ok(SrlImport::Imported)
        );
        assert_eq!(
            h.repo.import_srl(&admin(), None, &h.srl(5)).await,
            Ok(SrlImport::AlreadyImported)
        );
        let mut other = h.srl(5);
        other.envelope = h.srl(6).envelope;
        assert_eq!(
            h.repo.import_srl(&admin(), None, &other).await,
            Err(LicenseRepoError::SrlRollback {
                stored: 5,
                offered: 5
            })
        );
        assert_eq!(
            h.repo.import_srl(&admin(), None, &h.srl(4)).await,
            Err(LicenseRepoError::SrlRollback {
                stored: 5,
                offered: 4
            })
        );
        assert_eq!(h.global_revision().await, before + 1);
        assert_eq!(h.audits("srl.imported").await.len(), 1);
        let six = h.srl(6);
        h.repo.import_srl(&admin(), None, &six).await.unwrap();

        assert_eq!(h.global_revision().await, before + 2);
        let stored = sqlx::query!("SELECT sequence, srl_id FROM license_revocations")
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert_eq!((stored.sequence, stored.srl_id.as_str()), (6, "srl-6"));
        assert_eq!(h.repo.load_inputs().await.unwrap().srl, Some(six.envelope));
        let audits = h.audits("srl.imported").await;
        assert_eq!(audits.len(), 2);
        assert_eq!(audits[1].1["sequence"], json!(6));
        assert_eq!(audits[1].0, "srl-6");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn remove_is_soft_and_keeps_envelope() {
    bounded(async {
        let h = harness("license_remove_soft").await;
        let row = h.license(LicenseId::new(Ulid::new()), h.pg_now().await);
        h.repo.import_license(&admin(), None, &row).await.unwrap();
        let before = h.global_revision().await;

        h.repo.remove_license(&admin(), row.id).await.unwrap();

        assert_eq!(h.global_revision().await, before + 1);
        let stored = sqlx::query!(
            "SELECT envelope, removed_at IS NOT NULL AS \"removed!\", removed_by FROM licenses WHERE id = $1",
            to_uuid(row.id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert!(stored.removed);
        assert_eq!(stored.removed_by, Some(admin().actor_id));
        assert_eq!(stored.envelope, row.envelope);
        assert!(h.repo.load_inputs().await.unwrap().licenses.is_empty());
        let audits = h.audits("license.removed").await;
        assert_eq!(audits.len(), 1);
        assert_eq!(audits[0].0, row.id.to_string());

        assert_eq!(
            h.repo.remove_license(&admin(), row.id).await,
            Err(LicenseRepoError::NotFound)
        );
        assert_eq!(
            h.repo
                .remove_license(&admin(), LicenseId::new(Ulid::new()))
                .await,
            Err(LicenseRepoError::NotFound)
        );
        assert_eq!(h.global_revision().await, before + 1);
        assert_eq!(h.audits("license.removed").await.len(), 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn rejection_is_audited_without_the_envelope() {
    bounded(async {
        let h = harness("license_rejection_audit").await;
        let sha = [7u8; 32];
        h.repo
            .record_rejection(&admin(), "bad_signature", sha)
            .await
            .unwrap();
        let audits = h.audits("license.rejected").await;
        assert_eq!(audits.len(), 1);
        assert_eq!(audits[0].1["reason"], "bad_signature");
        assert_eq!(audits[0].1["envelope_sha256"], hex::encode(sha));
        assert_eq!(h.admin_audit_events("license.rejected").await, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn load_inputs_orders_licenses_by_id_and_reads_every_row() {
    bounded(async {
        let h = harness("license_load_inputs").await;
        let now = h.pg_now().await;
        let low = LicenseId::new(Ulid::from_parts(1, 1));
        let high = LicenseId::new(Ulid::from_parts(2, 1));
        h.repo
            .import_license(&admin(), None, &h.license(high, now))
            .await
            .unwrap();
        h.repo
            .import_license(&admin(), None, &h.license(low, now))
            .await
            .unwrap();
        h.repo.import_srl(&admin(), None, &h.srl(1)).await.unwrap();
        sqlx::query!(
            "UPDATE license_state SET over_limit_since = transaction_timestamp(), state = 'grace'"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!("UPDATE license_usage SET value = 3 WHERE name = 'orgs'")
            .execute(&h.pool)
            .await
            .unwrap();

        let inputs = h.repo.load_inputs().await.unwrap();

        let ids: Vec<LicenseId> = inputs.licenses.iter().map(|l| l.id).collect();
        assert_eq!(ids, vec![low, high]);
        let install = sqlx::query_scalar!("SELECT install_id FROM deployment_identity")
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert_eq!(inputs.install_id, install);
        assert_eq!(inputs.recorded_state, LicenseState::Grace);
        assert!(inputs.over_limit_since.is_some());
        assert!(inputs.srl.is_some());
        let usage: Vec<(&str, u64)> = inputs.usage.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        assert_eq!(
            usage,
            vec![("idp_users", 0), ("orgs", 3), ("teams", 0), ("users", 0)]
        );
        assert!(inputs.clock.pg_now >= now);
        assert_eq!(
            ts_to_micros(inputs.clock.high_water_at),
            h.clock_row().await.0
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn clock_tick_is_fenced_and_detects_rollback() {
    bounded(async {
        let h = harness("license_clock_tick").await;
        let current = h.elect(CLOCK_JOB, 2).await;
        let row_before = h.clock_row().await;
        assert!(matches!(
            h.repo.tick_clock(&lease(CLOCK_JOB, 1)).await,
            Err(LicenseRepoError::Fenced { .. })
        ));
        assert_eq!(h.clock_row().await, row_before);

        let normal = h.repo.tick_clock(&current).await.unwrap();
        assert!(normal.high_water_at >= normal.pg_now);
        assert_eq!(normal.rollback_detected_at, None);
        assert!(h.audits("license.clock_rollback").await.is_empty());

        sqlx::query!(
            "UPDATE license_clock SET high_water_at = transaction_timestamp() + interval '1 day'"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let ahead = h.clock_row().await;
        assert!(matches!(
            h.repo.tick_clock(&lease(CLOCK_JOB, 1)).await,
            Err(LicenseRepoError::Fenced { .. })
        ));
        assert_eq!(h.clock_row().await, ahead);
        assert!(h.license_alerts("license_clock_rollback").await.is_empty());
        let pg_day = h.pg_now().await.strftime("%Y-%m-%d").to_string();
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
             VALUES ($1, 'license', '{}', $2)",
            to_uuid(Ulid::new()),
            format!("license_clock_rollback:{pg_day}")
        )
        .execute(&h.pool)
        .await
        .unwrap();

        let rolled = h.repo.tick_clock(&current).await.unwrap();
        assert_eq!(ts_to_micros(rolled.high_water_at), ahead.0);
        assert_eq!(rolled.rollback_detected_at, Some(rolled.pg_now));
        assert_eq!(h.clock_row().await.1, Some(ts_to_micros(rolled.pg_now)));
        let audits = h.audits("license.clock_rollback").await;
        assert_eq!(audits.len(), 1);
        let alerts = h.license_alerts("license_clock_rollback").await;
        assert_eq!(alerts.len(), 1);
        assert_eq!(rolled.t_eval(), rolled.high_water_at);
        let day = rolled.high_water_at.strftime("%Y-%m-%d").to_string();
        assert_ne!(day, pg_day);
        assert_eq!(
            alerts[0].1.as_deref(),
            Some(format!("license_clock_rollback:{day}").as_str())
        );

        let again = h.repo.tick_clock(&current).await.unwrap();
        assert!(again.rollback_detected_at >= rolled.rollback_detected_at);
        assert_eq!(h.license_alerts("license_clock_rollback").await.len(), 1);
        assert_eq!(h.audits("license.clock_rollback").await.len(), 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn clock_tick_rollback_tolerance_is_the_domain_rule() {
    bounded(async {
        let h = harness("license_clock_tolerance").await;
        let current = h.elect(CLOCK_JOB, 2).await;

        sqlx::query!(
            "UPDATE license_clock
                SET high_water_at = transaction_timestamp() + interval '599 seconds'"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let within = h.repo.tick_clock(&current).await.unwrap();
        assert!(!is_rollback(within.pg_now, within.high_water_at));
        assert_eq!(within.rollback_detected_at, None);
        assert_eq!(h.clock_row().await.1, None);
        assert!(h.audits("license.clock_rollback").await.is_empty());

        sqlx::query!(
            "UPDATE license_clock
                SET high_water_at = transaction_timestamp() + interval '605 seconds'"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let beyond = h.repo.tick_clock(&current).await.unwrap();
        assert!(is_rollback(beyond.pg_now, beyond.high_water_at));
        assert_eq!(beyond.rollback_detected_at, Some(beyond.pg_now));
        assert_eq!(h.audits("license.clock_rollback").await.len(), 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn startup_high_water_cross_checks_append_only_tables() {
    bounded(async {
        let h = harness("license_startup_high_water").await;
        let at = sqlx::query_scalar!(
            r#"INSERT INTO audit_log (id, at, actor_kind, actor_id, action, target_kind, target_id)
               VALUES ($1, transaction_timestamp() + interval '2 hours', 'system', 'test',
                       'test.future', 'test', 'x')
               RETURNING (extract(epoch from at) * 1000000)::bigint AS "at!""#,
            to_uuid(Ulid::new())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert!(h.clock_row().await.0 < at);

        let high = h.repo.startup_high_water().await.unwrap();

        assert_eq!(ts_to_micros(high), at);
        assert_eq!(h.clock_row().await.0, at);
        assert_eq!(
            ts_to_micros(h.repo.clock_reading().await.unwrap().high_water_at),
            at
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn record_state_writes_only_on_change() {
    bounded(async {
        let h = harness("license_record_state").await;
        let current = h.elect(STATE_JOB, 3).await;
        let effective = LicenseId::new(Ulid::new());
        let t_eval = h.pg_now().await;
        let later = t_eval + SignedDuration::from_hours(48);
        let to_valid = StateRecord {
            from: LicenseState::Community,
            to: LicenseState::Valid,
            effective: Some(effective),
            t_eval,
            daily_alert: None,
        };
        assert!(matches!(
            h.repo.record_state(&lease(STATE_JOB, 2), &to_valid).await,
            Err(LicenseRepoError::Fenced { .. })
        ));
        assert_eq!(h.state_row().await.0, "community");
        assert!(h.audits("license.state_changed").await.is_empty());

        assert_eq!(
            h.repo.record_state(&current, &to_valid).await,
            Ok(RecordOutcome::Written)
        );
        assert_eq!(
            h.state_row().await,
            (
                "valid".to_owned(),
                Some(to_uuid(effective.ulid())),
                Some(ts_to_micros(t_eval))
            )
        );
        let audits = h.audits("license.state_changed").await;
        assert_eq!(audits.len(), 1);
        assert_eq!(audits[0].1["from"], "community");
        assert_eq!(audits[0].1["to"], "valid");
        assert_eq!(audits[0].1["t_eval"], t_eval.to_string());

        let unchanged = StateRecord {
            from: LicenseState::Valid,
            ..to_valid.clone()
        };
        assert_eq!(
            h.repo.record_state(&current, &unchanged).await,
            Ok(RecordOutcome::Unchanged)
        );
        assert_eq!(h.audits("license.state_changed").await.len(), 1);

        let stale_view = StateRecord {
            from: LicenseState::Community,
            to: LicenseState::Grace,
            daily_alert: Some(LicenseAlert::Grace),
            ..to_valid.clone()
        };
        assert_eq!(
            h.repo.record_state(&current, &stale_view).await,
            Ok(RecordOutcome::Stale)
        );
        assert_eq!(h.state_row().await.0, "valid");
        assert!(h.license_alerts("license_grace").await.is_empty());
        assert_eq!(h.audits("license.state_changed").await.len(), 1);

        let expiring = StateRecord {
            from: LicenseState::Valid,
            to: LicenseState::Expiring,
            daily_alert: Some(LicenseAlert::Expiring),
            t_eval: later,
            ..to_valid.clone()
        };
        assert_eq!(
            h.repo.record_state(&current, &expiring).await,
            Ok(RecordOutcome::Written)
        );
        let same_day = StateRecord {
            from: LicenseState::Expiring,
            ..expiring.clone()
        };
        assert_eq!(
            h.repo.record_state(&current, &same_day).await,
            Ok(RecordOutcome::Unchanged)
        );
        assert_eq!(h.state_row().await.0, "expiring");
        assert_eq!(h.audits("license.state_changed").await.len(), 2);
        let alerts = h.license_alerts("license_expiring").await;
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].0["state"], "expiring");
        let later_day = later.strftime("%Y-%m-%d").to_string();
        assert_eq!(
            alerts[0].1.as_deref(),
            Some(format!("license_expiring:{later_day}").as_str())
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn reconcile_fixes_drift() {
    bounded(async {
        let h = harness("license_reconcile_usage").await;
        let current = h.elect(USAGE_JOB, 1).await;
        let idp = h.insert_provider().await;
        h.insert_user("active", false).await;
        let scim = h.insert_user("active", false).await;
        h.link_identity(scim, idp, "scim").await;
        let platform = h.insert_user("active", false).await;
        h.link_identity(platform, idp, "platform_oidc").await;
        let disabled_saml = h.insert_user("disabled", false).await;
        h.link_identity(disabled_saml, idp, "saml").await;
        let deactivated_scim = h.insert_user("scim_deactivated", false).await;
        h.link_identity(deactivated_scim, idp, "scim").await;
        let deleted_jwt = h.insert_user("active", true).await;
        h.link_identity(deleted_jwt, idp, "jwt").await;
        let org = h.insert_org(false, false).await;
        let system_org = h.insert_org(true, false).await;
        h.insert_org(false, true).await;
        h.insert_team(org, false, false).await;
        h.insert_team(org, false, true).await;
        h.insert_team(org, true, false).await;
        h.insert_team(system_org, true, false).await;
        sqlx::query!(
            "UPDATE license_usage SET value = CASE name WHEN 'idp_users' THEN 50 WHEN 'orgs' THEN 40
                                                         WHEN 'teams' THEN 30 ELSE 99 END"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        assert!(matches!(
            h.repo.reconcile_usage(&lease(USAGE_JOB, 0)).await,
            Err(LicenseRepoError::Fenced { .. })
        ));
        assert_eq!(h.usage("users").await, 99);

        let drift = h.repo.reconcile_usage(&current).await.unwrap();

        let expected = [
            ("idp_users", 50, 1),
            ("orgs", 40, 1),
            ("teams", 30, 1),
            ("users", 99, 3),
        ];
        assert_eq!(
            drift,
            expected
                .iter()
                .map(|&(counter, stored, actual)| UsageDrift {
                    counter: counter.to_owned(),
                    stored,
                    actual
                })
                .collect::<Vec<_>>()
        );
        for (counter, _, actual) in expected {
            assert_eq!(h.usage(counter).await, i64::try_from(actual).unwrap());
        }
        let alerts = h.license_alerts("license_usage_drift").await;
        assert_eq!(alerts.len(), 4);
        assert_eq!(alerts[3].0["counter"], "users");
        assert_eq!(alerts[3].0["stored"], json!(99));
        assert_eq!(alerts[3].0["actual"], json!(3));
        assert!(h.repo.reconcile_usage(&current).await.unwrap().is_empty());
        h.close().await;
    })
    .await;
}
