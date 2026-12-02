//! The `optional_pre_call_checks` the core runs itself. A host runs the ones [`core_runs`] leaves
//! out, and a host that runs them all leaves [`PreCallChecks`] empty, so no check runs twice.
//!
//! Each check is up to three stages, one function each in the check's own file, that
//! [`PreCallChecks`] dispatches by `match` in config order. `admit` runs on the picked deployment
//! and may refuse it, and `settle` runs once the attempt's outcome is known. A check lacking a
//! stage has no arm for it.

mod enforce_model_rate_limits;

pub use enforce_model_rate_limits::{IoReservation, Taken};

use std::{sync::Arc, time::SystemTime};

use litellm_router_types::OptionalPreCallCheck;
use serde::Deserialize;

use crate::{
    cache::RouterCache,
    config::Op,
    error::Error,
    host::{IoTokenFacts, TokensUsed},
    registry::Deployment,
};

/// The `optional_pre_call_checks` entries the core runs itself, in the order listed.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(from = "Vec<OptionalPreCallCheck>")]
pub struct PreCallChecks {
    listed: Arc<[PreCallCheck]>,
}

/// What admitting an attempt took, which its `settle` stage settles.
#[derive(Debug, Default)]
pub(crate) struct Admitted {
    rate_limited: enforce_model_rate_limits::Admitted,
}

impl Admitted {
    /// What admitting an attempt took when it held `reservation` alone, as a deferred stream's
    /// host hands it back once the stream's usage is known.
    pub(crate) fn reserved(reservation: IoReservation) -> Self {
        Self {
            rate_limited: enforce_model_rate_limits::Admitted::reserved(reservation),
        }
    }

    /// The `itpm`/`otpm` reservation the attempt holds, which a host whose attempt is cancelled
    /// hands back itself.
    pub(crate) fn io_reservation(&self) -> Option<&IoReservation> {
        self.rate_limited.io.as_ref()
    }
}

/// What an attempt's `settle` stage settles.
pub(crate) enum Settled<'a> {
    /// The tokens a success used, or the ones the provider billed for an answer the attempt
    /// failed on, as their log reports them (`async_log_success_event`, `async_log_failure_event`).
    LoggedUsage {
        deployment: &'a Deployment,
        /// What admitting the attempt took, which settles on the same tokens. `None` for usage
        /// logged without its attempt.
        admitted: Option<&'a Admitted>,
        used: TokensUsed,
    },
    /// An attempt that never reached the provider: everything admitting it took goes back.
    Unsent(&'a Admitted),
    /// An attempt the provider failed and billed nothing for: the tokens it reserved go back.
    Unbilled(&'a Admitted),
    /// A deferred stream's end, from the host that held its reservation until then: the
    /// reservation settles on the tokens the stream `used`, which are logged apart from it.
    StreamEnded {
        admitted: &'a Admitted,
        used: TokensUsed,
    },
}

/// Whether the core has stages for `check`. A host runs the ones it does not.
pub fn core_runs(check: &OptionalPreCallCheck) -> bool {
    PreCallCheck::of(check).is_some()
}

#[derive(Debug)]
enum PreCallCheck {
    EnforceModelRateLimits(enforce_model_rate_limits::EnforceModelRateLimits),
}

impl PreCallCheck {
    fn of(check: &OptionalPreCallCheck) -> Option<Self> {
        use OptionalPreCallCheck::*;
        match check {
            EnforceModelRateLimits => Some(Self::EnforceModelRateLimits(Default::default())),
            PromptCaching
            | RouterBudgetLimiting
            | ResponsesApiDeploymentCheck
            | DeploymentAffinity
            | SessionAffinity
            | ForwardClientHeadersByModelGroup
            | EncryptedContentAffinity
            | Other(_) => None,
        }
    }
}

impl From<Vec<OptionalPreCallCheck>> for PreCallChecks {
    fn from(listed: Vec<OptionalPreCallCheck>) -> Self {
        Self::of(&listed)
    }
}

impl PreCallChecks {
    pub fn of(listed: &[OptionalPreCallCheck]) -> Self {
        Self {
            listed: listed.iter().filter_map(PreCallCheck::of).collect(),
        }
    }

    /// Whether an endpoint attempt on `deployment` reserves from its `itpm`/`otpm` windows, and so
    /// needs the host's [`IoTokenFacts`].
    pub(crate) fn reserves_io_tokens(&self, op: &Op, deployment: &Deployment) -> bool {
        self.listed.iter().any(|check| match check {
            PreCallCheck::EnforceModelRateLimits(check) => check.reserves_io_tokens(op, deployment),
        })
    }

    /// `async_pre_call_check` on the picked deployment. The first refusal ends the attempt, and
    /// hands back what the checks before it took.
    pub(crate) async fn admit(
        &self,
        cache: &impl RouterCache,
        deployment: &Deployment,
        io_facts: Option<&IoTokenFacts>,
        now: SystemTime,
    ) -> Result<Admitted, Error> {
        let mut admitted = Admitted::default();
        for check in self.listed.iter() {
            match check {
                PreCallCheck::EnforceModelRateLimits(check) => {
                    match check.admit(cache, deployment, io_facts, now).await {
                        Ok(rate_limited) => admitted.rate_limited = rate_limited,
                        Err(refusal) => {
                            self.settle(cache, Settled::Unsent(&admitted), now).await;
                            return Err(refusal);
                        }
                    }
                }
            }
        }
        Ok(admitted)
    }

    /// Each check's `settle` stage, which Python runs as `async_log_success_event` and
    /// `async_log_failure_event`.
    pub(crate) async fn settle(
        &self,
        cache: &impl RouterCache,
        settled: Settled<'_>,
        now: SystemTime,
    ) {
        for check in self.listed.iter() {
            match check {
                PreCallCheck::EnforceModelRateLimits(check) => {
                    check.settle(cache, &settled, now).await;
                }
            }
        }
    }
}
