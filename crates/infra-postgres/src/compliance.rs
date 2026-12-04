//! The stored evidence of one request for a compliance check (design §8.23.22): the guardrail
//! runs of `guardrail_results` and the model group the caller asked for, read through the
//! analytics pool. Both statements carry the request's organization.

use litellm_domain::ids::{OrgId, RequestId};
use litellm_ports::platform::{
    ComplianceRepo, ComplianceRepoError, RequestEvidence, StoredGuardrailRun,
};
use sqlx::PgPool;

use crate::ids::to_uuid;
use crate::pools::PgPools;

#[derive(Debug, Clone)]
pub struct PgComplianceRepo {
    pool: PgPool,
}

impl PgComplianceRepo {
    pub fn new(pools: &PgPools) -> PgComplianceRepo {
        PgComplianceRepo {
            pool: pools.analytics().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> ComplianceRepoError {
    ComplianceRepoError::Db(error.to_string())
}

impl ComplianceRepo for PgComplianceRepo {
    async fn evidence(
        &self,
        org: OrgId,
        request: RequestId,
    ) -> Result<RequestEvidence, ComplianceRepoError> {
        let (request, org) = (to_uuid(request.ulid()), to_uuid(org.ulid()));
        let guardrails = sqlx::query!(
            "SELECT mode, status
               FROM guardrail_results
              WHERE request_id = $1 AND org_id = $2
              ORDER BY created_at, guardrail_id, mode",
            request,
            org
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|row| StoredGuardrailRun {
            mode: row.mode,
            status: row.status,
        })
        .collect();
        let model = sqlx::query_scalar!(
            r#"SELECT g.name AS "name!"
                 FROM spend_events e
                 JOIN model_groups g ON g.id = e.requested_group_id
                WHERE e.request_id = $1 AND e.org_id = $2
                ORDER BY e.event_at, e.event_id
                LIMIT 1"#,
            request,
            org
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(RequestEvidence { model, guardrails })
    }
}
