//! License use cases (design §8.17.4–§8.17.8, §8.17.15; plan Task 13, D5, D45): the evaluator
//! that publishes the [`LicenseEvaluation`](litellm_domain::license::gate::LicenseEvaluation)
//! through a [`LicenseHandle`], the import and administration service, and the feature [`Gate`].

mod evaluator;
mod gate;
mod jobs;
mod service;

pub use evaluator::{LicenseEvaluator, LicenseHandle, LicenseSummary, LicenseWriter, Published};
pub use gate::{
    Gate, GateCounters, GatedConfigEntry, GatedConfigSource, GatedObject, RuntimeDecision,
    RuntimeGate,
};
pub use jobs::{LicenseClockTick, LicenseStateRecord, LicenseUsageReconcile};
pub use service::{
    ImportReport, ImportStatus, LicenseAdminFlows, LicenseApi, LicenseService, LicenseView,
};

use litellm_domain::ids::LicenseId;
use litellm_domain::license::feature::FeatureId;
use litellm_ports::license::{LicenseRejection, LicenseRepoError};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LicenseError {
    #[error("not permitted")]
    Forbidden,
    #[error("feature `{}` requires a license", feature.id())]
    LicenseRequired { feature: FeatureId },
    #[error("license rejected: {0}")]
    Rejected(LicenseRejection),
    /// The license id already belongs to a different envelope.
    #[error("license id already belongs to a different envelope")]
    Duplicate,
    #[error("revocation list sequence {offered} is not above the stored sequence {stored}")]
    SrlRollback { stored: u64, offered: u64 },
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    #[error("license not found")]
    NotFound,
    #[error("the grace period of license {license} ends beyond the time range")]
    GraceOverflow { license: LicenseId },
    #[error("invalid input: {0}")]
    Validation(String),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

impl From<LicenseRepoError> for LicenseError {
    fn from(e: LicenseRepoError) -> LicenseError {
        match e {
            LicenseRepoError::IdConflict { .. } => LicenseError::Duplicate,
            LicenseRepoError::IdempotencyMismatch => LicenseError::IdempotencyMismatch,
            LicenseRepoError::SrlRollback { stored, offered } => {
                LicenseError::SrlRollback { stored, offered }
            }
            LicenseRepoError::NotFound => LicenseError::NotFound,
            other @ (LicenseRepoError::Duplicate
            | LicenseRepoError::Fenced { .. }
            | LicenseRepoError::Persistence(_)) => LicenseError::Persistence(other.to_string()),
        }
    }
}
