//! The billing service of the call pipeline (design §8.7, §8.18.1; plan D33): admission,
//! dispatch and settlement over one [`BillingRepo`].

use litellm_domain::ids::{InstanceId, OperationId};
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, Admitted, BillingError, BillingRepo, Dispatched, Lease, SettleItem,
    SettleOutcome, SettlementBatch,
};

/// Billing use cases over a repository.
#[derive(Debug, Clone)]
pub struct Billing<R: BillingRepo> {
    repo: R,
}

impl<R: BillingRepo> Billing<R> {
    pub fn new(repo: R) -> Billing<R> {
        Billing { repo }
    }

    /// Creates the request's operations and reserves their bounds (one transaction).
    pub async fn admit(&self, batch: AdmissionBatch) -> Result<Admitted, AdmitError> {
        self.repo.admit(batch).await
    }

    /// Moves reserved operations to dispatched; the upstream call may start only after this
    /// returns `Ok`.
    pub async fn dispatch(
        &self,
        ops: &[OperationId],
        owner: InstanceId,
    ) -> Result<Dispatched, BillingError> {
        self.repo.dispatch(ops, owner).await
    }

    /// Settles one operation. A repeated settlement of a final operation is an idempotent
    /// success that returns the existing result (`SettleOutcome::Existing`, M2).
    pub async fn settle_one(
        &self,
        lease: Option<Lease>,
        item: SettleItem,
    ) -> Result<SettleOutcome, BillingError> {
        let op = item.op;
        let settled = self
            .repo
            .settle(SettlementBatch {
                lease,
                items: vec![item],
            })
            .await?;
        settled
            .items
            .into_iter()
            .find(|settled| settled.op == op)
            .map(|settled| settled.outcome)
            .ok_or_else(|| BillingError::Persistence(format!("no settlement outcome for {op}")))
    }
}
