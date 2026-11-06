//! How the end of an upstream job settles its operation (design §8.18.6.2, §8.7.1).

use crate::billing::{BillingEvent, SettlementBasis};

use super::JobTerminal;

/// A basis that no end of a job settles on: a job that ended with unknown or only estimated usage
/// is not settled, it waits for the authoritative figures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a {terminal:?} job cannot settle on a {basis:?} basis")]
pub struct UnsettlableEnd {
    pub terminal: JobTerminal,
    pub basis: SettlementBasis,
}

/// The ledger event of a job that reached `terminal` with usage known on `basis`. A completed job
/// reports its usage in full, so partial evidence only belongs to a job that was cut short.
pub fn terminal_to_event(
    terminal: JobTerminal,
    basis: SettlementBasis,
) -> Result<BillingEvent, UnsettlableEnd> {
    match (terminal, basis) {
        (JobTerminal::Completed, SettlementBasis::PartialEvidence)
        | (_, SettlementBasis::Unknown | SettlementBasis::ContractEstimated) => {
            Err(UnsettlableEnd { terminal, basis })
        }
        (_, basis) => Ok(BillingEvent::AsyncJobFinished { basis }),
    }
}
