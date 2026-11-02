//! Continuity domains (§8.3, ADR-024): replayable upstream state (encrypted reasoning, thinking
//! signatures) narrows routing to the deployments that can accept it. The single definition of
//! [`ContinuityDomain`] (P-3); routing constraints and provenance encoding both use it.

use serde::{Deserialize, Serialize};

use crate::ids::CredentialId;

use super::select::{CandidateFacts, Selection, SelectionInput, recovers_at, select};

/// `Credential`: encrypted reasoning is bound to the upstream account that produced it.
/// `ProviderFamily`: thinking signatures replay anywhere within one provider family.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ContinuityDomain {
    Credential(CredentialId),
    ProviderFamily(String),
}

impl ContinuityDomain {
    pub fn contains(&self, c: &CandidateFacts) -> bool {
        match self {
            ContinuityDomain::Credential(id) => c.credential == Some(*id),
            ContinuityDomain::ProviderFamily(family) => c.provider_family == *family,
        }
    }
}

/// Group policy once waiting cannot help: drop the bound items and route normally (lossy), or
/// fail with 409 `PinnedTargetUnavailable` (the default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuityPolicy {
    Strip,
    #[default]
    Fail,
}

persisted_names!(ContinuityPolicy, name, {
    Strip => "strip",
    Fail => "fail",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuityOutcome {
    Proceed,
    WaitUntil(u64),
    Strip,
    PinnedUnavailable,
}

/// Decide what a request constrained by `input.continuity` does. `Proceed` exactly when
/// [`select`] would choose a deployment; otherwise wait for the earliest in-domain recovery if it
/// falls within the remaining `ttft` budget, else apply `policy`.
pub fn continuity_outcome(
    input: &SelectionInput,
    now_ms: u64,
    ttft_remaining_ms: u64,
    policy: ContinuityPolicy,
) -> ContinuityOutcome {
    if input.continuity.is_none() || matches!(select(input, 0), Selection::Chosen { .. }) {
        return ContinuityOutcome::Proceed;
    }
    let deadline_ms = now_ms.saturating_add(ttft_remaining_ms);
    let earliest = input
        .candidates
        .iter()
        .filter_map(|c| recovers_at(input, c))
        .min();
    match (earliest, policy) {
        (Some(at_ms), _) if at_ms <= deadline_ms => ContinuityOutcome::WaitUntil(at_ms),
        (_, ContinuityPolicy::Strip) => ContinuityOutcome::Strip,
        (_, ContinuityPolicy::Fail) => ContinuityOutcome::PinnedUnavailable,
    }
}
