//! Reading billing operations for the management API (design §8.7.1, §8.11.8; plan P10 Task 26):
//! the review list and detail, the capture-rate checks and the audit row of a manual resolution.
//! The resolution itself is the ledger's own transaction (`PgBillingRepo::resolve`). Operations
//! that left the main table for the archive are not listed: an archived operation is final.

use litellm_domain::ids::{InstanceId, OperationId, OrgId, RequestId};
use litellm_domain::money::Money;
use litellm_ports::billing_ops::{
    BillingOpsRepo, CaptureCheck, OperationFilter, OperationView, ResolutionView, WorkerFacts,
};
use litellm_ports::tenancy::TenancyError;
use sqlx::PgPool;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::persistence;

/// Billing operation reads through the admin pool.
#[derive(Debug, Clone)]
pub struct PgBillingOpsRepo {
    pool: PgPool,
}

impl PgBillingOpsRepo {
    pub fn new(pools: &PgPools) -> PgBillingOpsRepo {
        PgBillingOpsRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn bad_filter(what: &str) -> TenancyError {
    TenancyError::Validation(format!("`{what}` is not valid"))
}

impl BillingOpsRepo for PgBillingOpsRepo {
    async fn list(&self, filter: &OperationFilter) -> Result<Vec<OperationView>, TenancyError> {
        let org = filter.org.map(|org| to_uuid(org.ulid()));
        let request = filter
            .request_id
            .as_deref()
            .map(|id| id.parse::<RequestId>().map(|r| to_uuid(r.ulid())))
            .transpose()
            .map_err(|_| bad_filter("request_id"))?;
        let after = filter
            .after
            .as_deref()
            .map(|id| id.parse::<OperationId>().map(|o| to_uuid(o.ulid())))
            .transpose()
            .map_err(|_| bad_filter("cursor"))?;
        let rows = sqlx::query!(
            r#"SELECT id, request_id, org_id, team_id, role, origin, state, charge_policy,
                      settlement_contract, upper_bound, settled_amount,
                      to_char(event_at AT TIME ZONE 'UTC',
                              'YYYY-MM-DD"T"HH24:MI:SS.US"Z"') AS "event_at!"
                 FROM billing_operations
                WHERE event_at >= ($1::text || 'T00:00:00Z')::timestamptz
                  AND event_at < ($2::text || 'T00:00:00Z')::timestamptz
                  AND ($3::text IS NULL OR state = $3)
                  AND ($4::uuid IS NULL OR org_id = $4)
                  AND ($5::uuid IS NULL OR request_id = $5)
                  AND ($6::uuid IS NULL OR id > $6)
                ORDER BY id
                LIMIT $7"#,
            filter.from,
            filter.to,
            filter.state,
            org,
            request,
            after,
            i64::from(filter.limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| OperationView {
                id: OperationId::new(from_uuid(r.id)),
                request_id: RequestId::from_ulid(from_uuid(r.request_id)).to_string(),
                org: OrgId::new(from_uuid(r.org_id)),
                team: from_uuid(r.team_id).to_string(),
                role: r.role,
                origin: r.origin,
                state: r.state,
                charge_policy: r.charge_policy,
                settlement_contract: r.settlement_contract,
                upper_bound: Money::new(r.upper_bound),
                settled_amount: r.settled_amount.map(Money::new),
                event_at: r.event_at,
                resolution: None,
            })
            .collect())
    }

    async fn worker_facts(&self, id: OperationId) -> Result<Option<WorkerFacts>, TenancyError> {
        let row = sqlx::query!(
            r#"SELECT COALESCE(taken_over_from, lease_owner) AS owner,
                      (extract(epoch from taken_over_at) * 1000000)::bigint AS "taken_over_us"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        row.map(|r| {
            Ok(WorkerFacts {
                owner: r.owner.map(|owner| InstanceId::new(from_uuid(owner))),
                taken_over_at: r
                    .taken_over_us
                    .map(ts_from_micros)
                    .transpose()
                    .map_err(persistence)?,
            })
        })
        .transpose()
    }

    async fn get(&self, id: OperationId) -> Result<Option<OperationView>, TenancyError> {
        let row = sqlx::query!(
            r#"SELECT id, request_id, org_id, team_id, role, origin, state, charge_policy,
                      settlement_contract, upper_bound, settled_amount,
                      to_char(event_at AT TIME ZONE 'UTC',
                              'YYYY-MM-DD"T"HH24:MI:SS.US"Z"') AS "event_at!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        let Some(r) = row else { return Ok(None) };
        let resolution = sqlx::query!(
            r#"SELECT decision, verified_amount, evidence, actor_user_id,
                      to_char(created_at AT TIME ZONE 'UTC',
                              'YYYY-MM-DD"T"HH24:MI:SS.US"Z"') AS "created_at!"
                 FROM billing_resolutions WHERE operation_id = $1
                ORDER BY created_at DESC, id DESC LIMIT 1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(Some(OperationView {
            id: OperationId::new(from_uuid(r.id)),
            request_id: RequestId::from_ulid(from_uuid(r.request_id)).to_string(),
            org: OrgId::new(from_uuid(r.org_id)),
            team: from_uuid(r.team_id).to_string(),
            role: r.role,
            origin: r.origin,
            state: r.state,
            charge_policy: r.charge_policy,
            settlement_contract: r.settlement_contract,
            upper_bound: Money::new(r.upper_bound),
            settled_amount: r.settled_amount.map(Money::new),
            event_at: r.event_at,
            resolution: resolution.map(|z| ResolutionView {
                decision: z.decision,
                verified_amount: z.verified_amount.map(Money::new),
                evidence: z.evidence,
                actor_user_id: from_uuid(z.actor_user_id).to_string(),
                created_at: z.created_at,
            }),
        }))
    }

    async fn capture_checks(
        &self,
        from: &str,
        to: &str,
    ) -> Result<Vec<CaptureCheck>, TenancyError> {
        let rows = sqlx::query!(
            r#"SELECT day::text AS "day!", provider, captured, billed, ratio
                 FROM spend_capture_checks
                WHERE day >= $1::text::date AND day < $2::text::date
                ORDER BY day DESC, provider"#,
            from,
            to
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| CaptureCheck {
                day: r.day,
                provider: r.provider,
                captured: Money::new(r.captured),
                billed: Money::new(r.billed),
                ratio: r.ratio.map(Money::new),
            })
            .collect())
    }
}
