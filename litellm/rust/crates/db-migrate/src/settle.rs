//! Decides how a failed attempt's history row is left: rolled back so the next deploy retries it, or unfinished
//! with a log that tells the operator what PostgreSQL proved.

use crate::{TRANSACTION_ROLLED_BACK_LOG, UNCONFIRMED_LOG};

/// How an attempt failed, as far as its history row is concerned.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Failed<'a> {
    /// The engine proved the SQL never ran.
    Unapplied,
    /// PostgreSQL reported the failure and the statement left nothing behind.
    Reported { detail: &'a str, retryable: bool },
    /// PostgreSQL reported the failure after the script may have committed part of its work.
    Partial { detail: &'a str },
}

/// The row's `logs` at the time of the failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Claim {
    /// The start marker, because the claim rolled back with the attempt's transaction.
    Released,
    /// The unconfirmed marker, because a standalone attempt committed its claim before running.
    Held,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Settlement {
    pub logs: Option<String>,
    pub rolled_back: bool,
}

/// A retryable failure of a concurrent index build is replayed, since the next deploy verifies and rebuilds it.
pub(crate) fn settle(failed: Failed<'_>, claim: Claim, rebuilds_index: bool) -> Settlement {
    let line = |head: &str, detail: &str| Some(format!("{head}\n{detail}"));
    match failed {
        Failed::Unapplied => Settlement {
            logs: (claim == Claim::Held).then(|| UNCONFIRMED_LOG.to_owned()),
            rolled_back: claim == Claim::Released,
        },
        Failed::Partial { detail } => Settlement {
            logs: line(UNCONFIRMED_LOG, detail),
            rolled_back: false,
        },
        Failed::Reported { detail, retryable } => {
            let replay = retryable && rebuilds_index;
            Settlement {
                logs: match claim {
                    Claim::Released => line(TRANSACTION_ROLLED_BACK_LOG, detail),
                    Claim::Held if replay => Some(detail.to_owned()),
                    Claim::Held => line(UNCONFIRMED_LOG, detail),
                },
                rolled_back: replay || (retryable && claim == Claim::Released),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    const DETAIL: &str = "deadlock detected";

    fn logs(head: Option<&str>) -> Option<String> {
        Some(head.map_or(DETAIL.to_owned(), |head| format!("{head}\n{DETAIL}")))
    }

    #[rstest]
    #[case::unapplied_before_commit(Failed::Unapplied, Claim::Released, false, None, true)]
    #[case::unapplied_after_claim(Failed::Unapplied, Claim::Held, false, Some(UNCONFIRMED_LOG.to_owned()), false)]
    #[case::partial(Failed::Partial { detail: DETAIL }, Claim::Released, true, logs(Some(UNCONFIRMED_LOG)), false)]
    #[case::rolled_back_retryable(Failed::Reported { detail: DETAIL, retryable: true }, Claim::Released, false, logs(Some(TRANSACTION_ROLLED_BACK_LOG)), true)]
    #[case::rolled_back_final(Failed::Reported { detail: DETAIL, retryable: false }, Claim::Released, true, logs(Some(TRANSACTION_ROLLED_BACK_LOG)), false)]
    #[case::standalone_retryable_index(Failed::Reported { detail: DETAIL, retryable: true }, Claim::Held, true, logs(None), true)]
    #[case::standalone_retryable(Failed::Reported { detail: DETAIL, retryable: true }, Claim::Held, false, logs(Some(UNCONFIRMED_LOG)), false)]
    #[case::standalone_final_index(Failed::Reported { detail: DETAIL, retryable: false }, Claim::Held, true, logs(Some(UNCONFIRMED_LOG)), false)]
    fn settles_the_history_row(
        #[case] failed: Failed<'_>,
        #[case] claim: Claim,
        #[case] rebuilds_index: bool,
        #[case] logs: Option<String>,
        #[case] rolled_back: bool,
    ) {
        assert_eq!(
            settle(failed, claim, rebuilds_index),
            Settlement { logs, rolled_back }
        );
    }
}
