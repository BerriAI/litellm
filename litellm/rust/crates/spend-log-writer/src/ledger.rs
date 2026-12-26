//! One Postgres transaction commits a request's spend log with its charge: applied to the spend
//! tables at once, or stored as a pending delivery for the Python accounting worker.

mod flusher;
mod statement;

pub use flusher::{LedgerStore, SpendLogFlusher};
pub(crate) use statement::spend_log_write;
pub use statement::{Retention, RowError};

use std::time::Duration;

use litellm_db::Error;
use litellm_repositories::{ChargedWrite, SpendLogRepository, SpendLogWrite};
use serde_json::Value;

/// What becomes of a request's charge when its log is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Charges {
    /// Stored as a `LiteLLM_SpendLogDelivery` row, which the Python accounting worker applies.
    Delivered,
    /// Applied to the spend tables in the transaction that writes the log, with no delivery row.
    Applied,
}

/// Python's default `SPEND_ROLLUP_LOCK_TIMEOUT_MS`.
pub const CHARGE_LOCK_TIMEOUT: Duration = Duration::from_millis(5000);

/// Commits statements to Postgres through the spend log repository, which reports each
/// statement and applies the deadlines; a transaction gives up after `transaction_timeout`.
pub struct PgLedgerStore {
    repository: SpendLogRepository,
    transaction_timeout: Duration,
    charges: Charges,
    charge_lock_timeout: Duration,
}

impl PgLedgerStore {
    /// A store that leaves each charge as a delivery for the Python accounting worker.
    pub fn new(repository: SpendLogRepository, transaction_timeout: Duration) -> Self {
        Self {
            repository,
            transaction_timeout,
            charges: Charges::Delivered,
            charge_lock_timeout: CHARGE_LOCK_TIMEOUT,
        }
    }

    /// How long an applied charge waits on a row another writer holds:
    /// `SPEND_ROLLUP_LOCK_TIMEOUT_MS`.
    pub fn with_charge_lock_timeout(self, charge_lock_timeout: Duration) -> Self {
        Self {
            charge_lock_timeout,
            ..self
        }
    }

    pub fn with_charges(self, charges: Charges) -> Self {
        Self { charges, ..self }
    }
}

impl LedgerStore for PgLedgerStore {
    async fn insert(&self, writes: &[SpendLogWrite]) -> Result<usize, Error> {
        match self.charges {
            Charges::Delivered => {
                self.repository
                    .insert_with_deliveries(writes, self.transaction_timeout)
                    .await
            }
            Charges::Applied => {
                let charged: Vec<ChargedWrite<'_>> = writes.iter().map(charged).collect();
                self.repository
                    .insert_with_charges(
                        &charged,
                        self.transaction_timeout,
                        self.charge_lock_timeout,
                    )
                    .await
            }
        }
    }
}

/// The write with its delivery's accounting payload projected into the rows it is charged to.
fn charged(write: &SpendLogWrite) -> ChargedWrite<'_> {
    ChargedWrite {
        log: write.log.as_ref(),
        charge_id: write
            .delivery
            .as_ref()
            .map(|delivery| delivery.delivery_id.as_str()),
        charge: write.delivery.as_ref().map_or_else(Vec::new, |delivery| {
            litellm_spend_log_row::project(&Value::Object(delivery.accounting_payload.clone()))
        }),
    }
}
