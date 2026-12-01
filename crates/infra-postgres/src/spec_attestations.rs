//! Attestations of appended provider specs (design §7.4.6, plan P5 Task 12 b). Every write adds
//! its `audit_log` row in the same transaction.

use std::collections::BTreeSet;

use litellm_domain::ids::DeploymentId;
use litellm_ports::spec_attestation::{AttestationError, NewAttestation, SpecAttestationRepo};
use sqlx::PgPool;
use ulid::Ulid;

use crate::ids::to_uuid;
use crate::pools::PgPools;

const FOREIGN_KEY_VIOLATION: &str = "23503";

/// Attestations through the admin pool.
#[derive(Debug, Clone)]
pub struct PgSpecAttestationRepo {
    pool: PgPool,
}

impl PgSpecAttestationRepo {
    pub fn new(pools: &PgPools) -> PgSpecAttestationRepo {
        PgSpecAttestationRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn persistence(error: sqlx::Error) -> AttestationError {
    AttestationError::Persistence(error.to_string())
}

impl SpecAttestationRepo for PgSpecAttestationRepo {
    async fn attest(&self, attestation: NewAttestation) -> Result<(), AttestationError> {
        if !attestation.has_evidence() {
            return Err(AttestationError::EvidenceMissing);
        }
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        sqlx::query!(
            "INSERT INTO provider_spec_attestations (spec_id, spec_hash, attested_by, contract_evidence)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (spec_id, spec_hash) DO UPDATE
               SET attested_by = EXCLUDED.attested_by,
                   contract_evidence = EXCLUDED.contract_evidence,
                   attested_at = now(),
                   breach_flagged_at = NULL",
            attestation.spec_id,
            &attestation.spec_hash[..],
            to_uuid(attestation.attested_by.ulid()),
            attestation.contract_evidence,
        )
        .execute(&mut *tx)
        .await
        .map_err(|error| match error.as_database_error().and_then(|e| e.code()) {
            Some(code) if code == FOREIGN_KEY_VIOLATION => AttestationError::UnknownUser,
            _ => persistence(error),
        })?;
        sqlx::query!(
            "INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id, details)
             VALUES ($1, 'user', $2, 'provider_spec.attested', 'provider_spec', $3, $4)",
            to_uuid(Ulid::new()),
            attestation.attested_by.to_string(),
            attestation.spec_id,
            serde_json::json!({ "spec_hash": hex::encode(attestation.spec_hash) }),
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
    }

    async fn is_attested(
        &self,
        spec_id: &str,
        spec_hash: &[u8; 32],
    ) -> Result<bool, AttestationError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (
                 SELECT 1 FROM provider_spec_attestations
                  WHERE spec_id = $1 AND spec_hash = $2 AND breach_flagged_at IS NULL
               ) AS "attested!""#,
            spec_id,
            &spec_hash[..],
        )
        .fetch_one(&self.pool)
        .await
        .map_err(persistence)
    }

    async fn attested_hashes(&self) -> Result<BTreeSet<(String, [u8; 32])>, AttestationError> {
        let rows = sqlx::query!(
            "SELECT spec_id, spec_hash FROM provider_spec_attestations WHERE breach_flagged_at IS NULL"
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|row| {
                <[u8; 32]>::try_from(row.spec_hash.as_slice())
                    .map(|hash| (row.spec_id, hash))
                    .map_err(|_| {
                        AttestationError::Persistence("stored spec_hash is not 32 bytes".to_owned())
                    })
            })
            .collect()
    }

    async fn flag_breach(
        &self,
        spec_id: &str,
        spec_hash: &[u8; 32],
        deployment: DeploymentId,
    ) -> Result<bool, AttestationError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let flagged = sqlx::query!(
            "UPDATE provider_spec_attestations SET breach_flagged_at = clock_timestamp()
              WHERE spec_id = $1 AND spec_hash = $2 AND breach_flagged_at IS NULL",
            spec_id,
            &spec_hash[..],
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?
        .rows_affected();
        if flagged > 0 {
            sqlx::query!(
                "INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id, details)
                 VALUES ($1, 'system', 'contract_overage', 'provider_spec.breach_flagged', 'provider_spec', $2, $3)",
                to_uuid(Ulid::new()),
                spec_id,
                serde_json::json!({
                    "spec_hash": hex::encode(spec_hash),
                    "deployment_id": deployment.to_string(),
                }),
            )
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
        }
        tx.commit().await.map_err(persistence)?;
        Ok(flagged > 0)
    }
}

impl litellm_ports::spec_attestation::AttestationStates for PgSpecAttestationRepo {
    async fn states(
        &self,
    ) -> Result<std::collections::BTreeMap<(String, [u8; 32]), bool>, AttestationError> {
        let rows = sqlx::query!(
            r#"SELECT spec_id, spec_hash, breach_flagged_at IS NOT NULL AS "breached!"
               FROM provider_spec_attestations"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|row| {
                <[u8; 32]>::try_from(row.spec_hash.as_slice())
                    .map(|hash| ((row.spec_id, hash), row.breached))
                    .map_err(|_| {
                        AttestationError::Persistence("stored spec_hash is not 32 bytes".to_owned())
                    })
            })
            .collect()
    }
}
