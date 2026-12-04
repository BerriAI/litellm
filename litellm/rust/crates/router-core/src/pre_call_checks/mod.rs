//! The `optional_pre_call_checks` the core runs itself. A host runs the ones [`core_runs`] leaves
//! out, and a host that runs them all leaves [`PreCallChecks`] empty, so no check runs twice.
//!
//! Each check is up to three stages, one function each in the check's own file, that
//! [`PreCallChecks`] dispatches by `match` in config order. `filter` narrows the candidates before
//! the pick, `admit` runs on the picked deployment and may refuse it, and `settle` runs once the
//! attempt's outcome is known.

mod encrypted_content_affinity;
mod enforce_model_rate_limits;

use std::{sync::Arc, time::SystemTime};

use litellm_router_types::OptionalPreCallCheck;
use serde::Deserialize;

use crate::{
    cache::RouterCache,
    error::Error,
    registry::{Deployment, Registry},
};

/// The `optional_pre_call_checks` entries the core runs itself, in the order listed.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(from = "Vec<OptionalPreCallCheck>")]
pub struct PreCallChecks {
    listed: Arc<[PreCallCheck]>,
}

/// What a check's `filter` stage reads of a request and of the attempts it already made.
pub(crate) struct FilterFacts<'a> {
    /// The deployment the encrypted reasoning the request replays names as the one that produced
    /// it.
    pub(crate) encrypted_reasoning_origin: Option<&'a str>,
    /// `_target_order`: the order level the pick is held to.
    pub(crate) target_order: Option<i64>,
    /// `_excluded_deployment_ids`: never picked.
    pub(crate) excluded_ids: &'a [String],
    /// `_retry_skipped_deployment_ids`: the deployments an attempt of the request failed on.
    pub(crate) skipped_ids: &'a [String],
}

/// What an attempt's `settle` stage settles.
pub(crate) enum Settled<'a> {
    /// The tokens a success used, or the ones the provider billed for an answer the attempt
    /// failed on, as their log reports them (`async_log_success_event`, `async_log_failure_event`).
    LoggedUsage {
        deployment: &'a Deployment,
        total_tokens: u64,
    },
}

/// Whether the core has stages for `check`. A host runs the ones it does not.
pub fn core_runs(check: &OptionalPreCallCheck) -> bool {
    PreCallCheck::of(check).is_some()
}

#[derive(Debug)]
enum PreCallCheck {
    EncryptedContentAffinity,
    EnforceModelRateLimits(enforce_model_rate_limits::EnforceModelRateLimits),
}

impl PreCallCheck {
    fn of(check: &OptionalPreCallCheck) -> Option<Self> {
        use OptionalPreCallCheck::*;
        match check {
            EnforceModelRateLimits => Some(Self::EnforceModelRateLimits(
                enforce_model_rate_limits::EnforceModelRateLimits,
            )),
            EncryptedContentAffinity => Some(Self::EncryptedContentAffinity),
            PromptCaching
            | RouterBudgetLimiting
            | ResponsesApiDeploymentCheck
            | DeploymentAffinity
            | SessionAffinity
            | ForwardClientHeadersByModelGroup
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

    /// Each check's `filter` stage (`async_filter_deployments`), before the pick.
    pub(crate) fn filter(
        &self,
        registry: &Registry,
        candidates: Vec<Arc<Deployment>>,
        facts: &FilterFacts<'_>,
    ) -> Vec<Arc<Deployment>> {
        self.listed
            .iter()
            .fold(candidates, |kept, check| match check {
                PreCallCheck::EncryptedContentAffinity => {
                    encrypted_content_affinity::filter(registry, kept, facts)
                }
                PreCallCheck::EnforceModelRateLimits(_) => kept,
            })
    }

    /// `async_pre_call_check` on the picked deployment. The first refusal ends the attempt.
    pub(crate) async fn admit(
        &self,
        cache: &impl RouterCache,
        deployment: &Deployment,
        now: SystemTime,
    ) -> Result<(), Error> {
        for check in self.listed.iter() {
            match check {
                PreCallCheck::EncryptedContentAffinity => {}
                PreCallCheck::EnforceModelRateLimits(check) => {
                    check.admit(cache, deployment, now).await?;
                }
            }
        }
        Ok(())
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
                PreCallCheck::EncryptedContentAffinity => {}
                PreCallCheck::EnforceModelRateLimits(check) => {
                    check.settle(cache, &settled, now).await;
                }
            }
        }
    }
}
