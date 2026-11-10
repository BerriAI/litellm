//! The turn-boundary transaction of a realtime session (design §4.2 Session shape, §8.18.5.2):
//! the settlement of turn N, the admission of turn N + 1 and its dispatch commit together, so
//! that the upstream never has a billable window without a committed intent.

use litellm_domain::ids::{InstanceId, OperationId};
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, ArmedTurn, BillingError, SettlementBatch,
};
use litellm_ports::clock::IdGen;
use sqlx::{PgPool, Postgres, Transaction};

use super::{BillingConfig, Statements, admit, dispatch_in, settle};
use crate::ids::duration_to_micros;

/// The checked parts of one turn boundary.
struct Boundary<'a> {
    settlement: settle::Prepared,
    next: &'a AdmissionBatch,
    admission: admit::Prepared<'a>,
    ttl_us: i64,
    owner: InstanceId,
}

pub(super) async fn settle_and_arm(
    pool: &PgPool,
    ids: &dyn IdGen,
    cfg: BillingConfig,
    settlement: SettlementBatch,
    next: &AdmissionBatch,
    owner: InstanceId,
    n: &mut Statements,
) -> Result<ArmedTurn, AdmitError> {
    let boundary = Boundary {
        settlement: settle::prepare(settlement).map_err(from_billing)?,
        next,
        admission: admit::prepare(next, ids, cfg)?
            .ok_or(AdmitError::InvalidBatch("a turn to arm has an operation"))?,
        ttl_us: duration_to_micros(cfg.lease_ttl).map_err(persistence)?,
        owner,
    };
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match arm_in(&mut tx, ids, boundary, n).await {
        Ok(armed) => {
            tx.commit().await.map_err(persistence)?;
            Ok(armed)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

async fn arm_in(
    tx: &mut Transaction<'static, Postgres>,
    ids: &dyn IdGen,
    boundary: Boundary<'_>,
    n: &mut Statements,
) -> Result<ArmedTurn, AdmitError> {
    let settled = settle::settle_in(tx, ids, boundary.settlement, n)
        .await
        .map_err(from_billing)?;
    let admitted = admit::admit_in(tx, boundary.next, boundary.admission, n).await?;
    let armed: Vec<OperationId> = admitted.ops.iter().map(|op| op.id).collect();
    let dispatched = dispatch_in(tx, boundary.ttl_us, &armed, boundary.owner, n)
        .await
        .map_err(from_billing)?;
    Ok(ArmedTurn {
        settled,
        admitted,
        dispatched,
    })
}

/// A settlement or dispatch failure as the admission error of the combined transaction: a
/// persistence failure stays one, every other refusal travels as `AdmitError::Billing`.
fn from_billing(e: BillingError) -> AdmitError {
    match e {
        BillingError::Persistence(reason) => AdmitError::Persistence(reason),
        other => AdmitError::Billing(other),
    }
}

fn persistence(e: impl std::fmt::Display) -> AdmitError {
    AdmitError::Persistence(e.to_string())
}
