//! Fallback chains (§8.3): after retries are spent, the classified chain for the error takes
//! precedence over (replaces) the group's generic chain. Targets are model group ids (§6.3).
//! The budget chain is apart: it is tried when a budget on the group itself refuses the
//! request's first admission, never after an upstream error.

use serde::{Deserialize, Serialize};

use crate::ids::ModelGroupId;
use crate::limits::LimitScope;
use crate::resource::ResourceRef;

use super::error_class::UpstreamErrorClass;

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FallbackPolicy {
    pub generic: Vec<ModelGroupId>,
    pub context_window: Vec<ModelGroupId>,
    pub content_policy: Vec<ModelGroupId>,
    /// The groups tried when a budget on this group refuses the request's first admission
    /// (`budget_fallbacks`, design §8.3 and appendix A.3.3, ruling 126).
    pub budget: Vec<ModelGroupId>,
}

/// The chain a target came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackKind {
    ContextWindow,
    ContentPolicy,
    Generic,
}

/// Targets in the order to try them, each group once (at its first position). A non-empty
/// classified chain replaces the generic one; an empty or absent one leaves the generic chain
/// (`litellm/router.py:9159-9230`). A `BadRequest` would fail the same way on every target, so it
/// has no fallback (`litellm/router_utils/fallback_event_handlers.py`
/// `is_bad_request_without_fallback`).
pub fn fallback_chain(
    class: UpstreamErrorClass,
    policy: &FallbackPolicy,
) -> Vec<(FallbackKind, ModelGroupId)> {
    let classified = match class {
        UpstreamErrorClass::BadRequest => return Vec::new(),
        UpstreamErrorClass::ContextWindow => {
            Some((FallbackKind::ContextWindow, &policy.context_window))
        }
        UpstreamErrorClass::ContentPolicy => {
            Some((FallbackKind::ContentPolicy, &policy.content_policy))
        }
        UpstreamErrorClass::RateLimited
        | UpstreamErrorClass::Auth
        | UpstreamErrorClass::PaymentRequired
        | UpstreamErrorClass::NotFound
        | UpstreamErrorClass::Timeout
        | UpstreamErrorClass::Server
        | UpstreamErrorClass::Overloaded
        | UpstreamErrorClass::Connection => None,
    };
    let (kind, groups) = classified
        .filter(|(_, groups)| !groups.is_empty())
        .unwrap_or((FallbackKind::Generic, &policy.generic));
    once_each(groups)
        .into_iter()
        .map(|group| (kind, group))
        .collect()
}

/// The budget chain of `policy` in order, each group once (design §8.3, ruling 126).
pub fn budget_chain(policy: &FallbackPolicy) -> Vec<ModelGroupId> {
    once_each(&policy.budget)
}

/// Whether a budget refusal on `scope` opens the budget chain of `group`: only a budget on that
/// group itself (any owner's per-model budget) does. A refusal of an owner's whole budget does
/// not, since every target would spend from the same budget.
pub fn opens_budget_chain(scope: &LimitScope, group: ModelGroupId) -> bool {
    scope.resource == Some(ResourceRef::ModelGroup(group))
}

/// `groups` in order, each group at its first position only.
fn once_each(groups: &[ModelGroupId]) -> Vec<ModelGroupId> {
    groups.iter().fold(Vec::new(), |mut chain, group| {
        if !chain.contains(group) {
            chain.push(*group);
        }
        chain
    })
}
