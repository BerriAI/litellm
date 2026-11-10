//! Leases and the uncertain backlog (design §8.7; plan D7–D9): renewal by the lease holder, the
//! recovery claim of expired leases and the backlog thresholds read by admission. Each is one
//! statement; the recovery transition itself (`expire`) goes through the settlement engine.

use litellm_domain::billing::{BillingOpState, SettlementContract};
use std::str::FromStr;

use litellm_domain::ids::{DeploymentId, InstanceId, OperationId, OrgId, ResponseId};
use litellm_ports::billing::{BacklogSnapshot, BillingError, ExpiredOp, Lease};
use sqlx::PgPool;
use uuid::Uuid;

use super::{BillingConfig, Statements, generation_of, parse_state, persistence};
use crate::error::DbError;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros};

/// One statement: the request's operations still held under `lease` (dispatched, same owner and
/// generation) and its reserved operations not yet dispatched (no owner: attached operations
/// admitted with the request) are locked in id order and get `lease_until = clock_timestamp() +
/// ttl` (D7). A reserved operation is renewed only when one of `ops` of the same request carries
/// the lease, so a gateway can never keep another request's reservation alive. When any of `ops`
/// carries a later generation (the lease was taken over), nothing is renewed. `LeaseLost` when nothing was renewed or any of the operations carries a later
/// generation (taken over by recovery or a resolution).
pub(super) async fn renew(
    pool: &PgPool,
    cfg: BillingConfig,
    ops: &[OperationId],
    lease: Lease,
    n: &mut Statements,
) -> Result<jiff::Timestamp, BillingError> {
    let ids: Vec<Uuid> = ops.iter().map(|op| to_uuid(op.ulid())).collect();
    let ttl_us = duration_to_micros(cfg.lease_ttl).map_err(persistence)?;
    let generation = i64::try_from(lease.generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))?;
    n.sent();
    let row = sqlx::query!(
        r#"WITH locked AS (
             SELECT id FROM billing_operations
              WHERE id = ANY($1)
                AND ((state = 'dispatched' AND lease_generation = $2 AND lease_owner = $3)
                     OR (state = 'reserved' AND lease_owner IS NULL
                         AND request_id IN (SELECT request_id FROM billing_operations
                                             WHERE id = ANY($1) AND lease_owner = $3
                                               AND lease_generation = $2)))
                AND NOT EXISTS (SELECT 1 FROM billing_operations
                                 WHERE id = ANY($1) AND lease_generation > $2)
              ORDER BY id
                FOR UPDATE),
           up AS (
             UPDATE billing_operations o
                SET lease_until = clock_timestamp() + $4::bigint * interval '1 microsecond'
               FROM locked
              WHERE o.id = locked.id
             RETURNING o.lease_until)
           SELECT (SELECT count(*) FROM up) AS "renewed!",
                  (SELECT (extract(epoch FROM max(lease_until)) * 1000000)::bigint FROM up)
                    AS "until_us?",
                  (SELECT count(*) FROM billing_operations
                    WHERE id = ANY($1) AND lease_generation > $2) AS "taken!""#,
        &ids,
        generation,
        to_uuid(lease.owner.ulid()),
        ttl_us
    )
    .fetch_one(pool)
    .await
    .map_err(persistence)?;
    match (row.renewed, row.until_us, row.taken) {
        (1.., Some(until), 0) => ts_from_micros(until).map_err(persistence),
        _ => Err(BillingError::LeaseLost),
    }
}

/// One statement: up to `limit` reserved (and, unless `skip_dispatched`, dispatched) operations
/// whose `lease_until` is before PostgreSQL's clock and whose next recovery attempt is not ahead,
/// earliest due first (the next attempt of a row tried before, else its lease expiry),
/// `FOR UPDATE SKIP LOCKED` so rows being settled or expired elsewhere are passed over (D8). Each
/// claimed row's `recovery_retry_at` becomes `retry_after` from now: a row whose recovery then
/// fails is not claimed before that and then queues behind the rows due earlier, so failing rows
/// never fill every claim and starve the others (E-FR-1 ⑥); a row recovery moves leaves the
/// claimable states.
pub(super) async fn claim_expired(
    pool: &PgPool,
    limit: u32,
    skip_dispatched: bool,
    retry_after: std::time::Duration,
    n: &mut Statements,
) -> Result<Vec<ExpiredOp>, BillingError> {
    let retry_us = duration_to_micros(retry_after).map_err(persistence)?;
    let states: Vec<String> = if skip_dispatched {
        vec![BillingOpState::Reserved.name().to_owned()]
    } else {
        vec![
            BillingOpState::Reserved.name().to_owned(),
            BillingOpState::Dispatched.name().to_owned(),
        ]
    };
    n.sent();
    let rows = sqlx::query!(
        "WITH c AS (
           SELECT id FROM billing_operations
            WHERE state = ANY($1) AND lease_until < clock_timestamp()
              AND (recovery_retry_at IS NULL OR recovery_retry_at <= clock_timestamp())
            ORDER BY COALESCE(recovery_retry_at, lease_until), id
            LIMIT $2
              FOR UPDATE SKIP LOCKED)
         UPDATE billing_operations o
            SET recovery_retry_at = clock_timestamp() + $3::bigint * interval '1 microsecond'
           FROM c
          WHERE o.id = c.id
         RETURNING o.id, o.state, o.settlement_contract, o.lease_generation, o.lease_owner,
                   o.org_id, o.deployment_id, o.response_id",
        &states,
        i64::from(limit),
        retry_us
    )
    .fetch_all(pool)
    .await
    .map_err(persistence)?;
    rows.into_iter()
        .map(|row| {
            let contract: SettlementContract = row.settlement_contract.parse().map_err(|_| {
                persistence(DbError::Unreadable {
                    column: "billing_operations.settlement_contract",
                    value: row.settlement_contract.clone(),
                })
            })?;
            Ok(ExpiredOp {
                id: OperationId::new(from_uuid(row.id)),
                state: parse_state(&row.state).map_err(persistence)?,
                contract,
                generation: generation_of(row.lease_generation)?,
                lease_owner: row.lease_owner.map(|id| InstanceId::new(from_uuid(id))),
                org: OrgId::new(from_uuid(row.org_id)),
                deployment: row.deployment_id.map(|id| DeploymentId::new(from_uuid(id))),
                response: row
                    .response_id
                    .as_deref()
                    .map(|raw| {
                        ResponseId::from_str(raw).map_err(|_| {
                            persistence(DbError::Unreadable {
                                column: "billing_operations.response_id",
                                value: raw.to_owned(),
                            })
                        })
                    })
                    .transpose()?,
            })
        })
        .collect()
}

/// One statement: the backlog rows over the organization threshold and the deployments whose
/// total over all organizations exceeds the platform threshold (D9; "over" is strictly greater).
pub(super) async fn backlog(
    pool: &PgPool,
    org_threshold: u64,
    platform_threshold: u64,
    n: &mut Statements,
) -> Result<BacklogSnapshot, BillingError> {
    let threshold = |t: u64| {
        i64::try_from(t).map_err(|_| persistence(DbError::IntegerOutOfRange("backlog threshold")))
    };
    let (org_threshold, platform_threshold) =
        (threshold(org_threshold)?, threshold(platform_threshold)?);
    n.sent();
    let rows = sqlx::query!(
        r#"SELECT org_id, deployment_id, org_blocked AS "org_blocked!",
                  platform_blocked AS "platform_blocked!"
             FROM (SELECT org_id, deployment_id, uncertain_count > $1::bigint AS org_blocked,
                          deployment_id IS NOT NULL
                            AND sum(uncertain_count) OVER (PARTITION BY deployment_id)
                                > $2::bigint AS platform_blocked
                     FROM billing_backlog
                    WHERE uncertain_count > 0) b
            WHERE org_blocked OR platform_blocked"#,
        org_threshold,
        platform_threshold
    )
    .fetch_all(pool)
    .await
    .map_err(persistence)?;
    let mut snapshot = BacklogSnapshot::default();
    for row in rows {
        let org = OrgId::new(from_uuid(row.org_id));
        let Some(deployment) = row.deployment_id.map(|d| DeploymentId::new(from_uuid(d))) else {
            // The organization-level backlog of operations without a deployment (E-FR-1 ⑥).
            if row.org_blocked {
                snapshot.blocked_orgs.insert(org);
            }
            continue;
        };
        if row.org_blocked {
            snapshot.blocked_pairs.insert((org, deployment));
        }
        if row.platform_blocked {
            snapshot.blocked_deployments.insert(deployment);
        }
    }
    Ok(snapshot)
}
