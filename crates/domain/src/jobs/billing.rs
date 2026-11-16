//! How the end of an upstream job settles its operation (design §8.18.6.2, §8.7.1).

use std::num::NonZeroU64;

use crate::billing::{BillingEvent, SettlementBasis};
use crate::router::policy::FailedJobBilling;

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
/// reports its usage in full, so partial evidence only belongs to a job that was cut short or
/// stopped for its client.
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

/// The deployment of a video job did not say how a failed job is billed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the video deployment does not declare failed_job_billing")]
pub struct UndeclaredFailedJobBilling;

/// The basis a job the provider reports as failed settles on, by what the deployment declares:
/// `charged` bills the usage the job would have had, `free` proves zero. Nothing is assumed for a
/// deployment that declares nothing, so no failed job is ever billed zero by default.
pub fn failed_basis(
    declared: Option<FailedJobBilling>,
) -> Result<SettlementBasis, UndeclaredFailedJobBilling> {
    match declared {
        Some(FailedJobBilling::Charged) => Ok(SettlementBasis::Authoritative),
        Some(FailedJobBilling::Free) => Ok(SettlementBasis::ProvenZero),
        None => Err(UndeclaredFailedJobBilling),
    }
}

/// The tokens a training job is bounded by: the training file's bytes (a token is at least
/// `min_bytes_per_token` bytes) for each epoch it may run.
pub fn training_tokens_bound(
    file_bytes: u64,
    min_bytes_per_token: NonZeroU64,
    epochs: u64,
) -> Option<u64> {
    file_bytes
        .div_ceil(min_bytes_per_token.get())
        .checked_mul(epochs)
}

/// The tokens a job that stopped after `completed_epochs` of `total_epochs` is charged when the
/// provider reports no token count: the bound's share for the epochs done, rounded up so the
/// charge never undershoots what the epochs can have trained. `None` for a job with no epochs.
pub fn partial_training_tokens(
    bound_tokens: u64,
    completed_epochs: u64,
    total_epochs: u64,
) -> Option<u64> {
    if total_epochs == 0 {
        return None;
    }
    let done = u128::from(completed_epochs.min(total_epochs));
    let scaled = u128::from(bound_tokens).checked_mul(done)?;
    u64::try_from(scaled.div_ceil(u128::from(total_epochs))).ok()
}

/// The resolution label a video size is priced under: the shorter side and `p`, so
/// `1280x720` and `720x1280` are both `720p`. A size that is not `<width>x<height>` of plain
/// digits has no label.
pub fn video_resolution(size: &str) -> Option<String> {
    let (width, height) = size.split_once('x')?;
    let side = |text: &str| -> Option<u32> {
        if text.is_empty() || text.len() > 5 || !text.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        text.parse::<u32>().ok().filter(|n| *n > 0)
    };
    Some(format!("{}p", side(width)?.min(side(height)?)))
}

/// The clip length a request names, in whole seconds from 1 to `max`.
pub fn video_seconds(text: &str, max: u32) -> Option<u32> {
    if text.is_empty() || text.len() > 4 || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<u32>().ok().filter(|n| (1..=max).contains(n))
}
