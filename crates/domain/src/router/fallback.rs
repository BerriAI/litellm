//! Fallback chains (§8.3): after retries are spent, the classified chain for the error takes
//! precedence over (replaces) the group's generic chain. Targets are model group ids (§6.3).

use serde::{Deserialize, Serialize};

use crate::ids::ModelGroupId;

use super::error_class::UpstreamErrorClass;

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FallbackPolicy {
    pub generic: Vec<ModelGroupId>,
    pub context_window: Vec<ModelGroupId>,
    pub content_policy: Vec<ModelGroupId>,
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
    groups.iter().fold(Vec::new(), |mut chain, group| {
        if !chain.iter().any(|(_, seen)| seen == group) {
            chain.push((kind, *group));
        }
        chain
    })
}
