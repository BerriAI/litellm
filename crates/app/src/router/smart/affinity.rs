//! Session affinity of a smart router group (design §8.24.1): a session keeps the group it was
//! routed to for `session_affinity_ttl_seconds`. A pin is a hint, never an authorization: the
//! pinned group must still be one of the profile's candidates and one the caller may use now, so a
//! revoked grant or an edited profile breaks the pin. A store that fails is a pin that is not
//! there, and the request is classified as if the session were new.

use std::time::Duration;

use litellm_domain::ids::ModelGroupId;
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::RouterProfileConfig;
use litellm_ports::smart_state::{AffinityEntry, SmartAffinity};

use super::hook::{SmartCtx, SmartStrategy, StrategyDecision, resolve_target};
use crate::router::group_row;

/// How long a session keeps its group, for the profile kinds that route with affinity.
pub(super) fn ttl_of(config: &RouterProfileConfig) -> Option<Duration> {
    match config {
        RouterProfileConfig::Complexity(cfg) if cfg.session_affinity => {
            Some(Duration::from_secs(cfg.session_affinity_ttl_seconds))
        }
        _ => None,
    }
}

/// The decision a live pin stands for, with its lifetime refreshed; `None` when the session has no
/// pin, the store fails, or the pinned group may no longer be used.
pub(super) async fn pinned(
    store: &dyn SmartAffinity,
    strategy: &dyn SmartStrategy,
    cx: &SmartCtx<'_>,
    router: ModelGroupId,
    session: &str,
    ttl: Duration,
) -> Option<StrategyDecision> {
    let entry = match store.get(router, cx.principal.org, session, ttl).await {
        Ok(entry) => entry?,
        Err(error) => {
            tracing::warn!(%router, %error, "session affinity read failed; classifying instead");
            return None;
        }
    };
    let name = group_row(cx.snapshot, cx.principal, entry.target)?
        .name
        .clone();
    let candidate = strategy
        .candidate_groups(cx.profile)
        .iter()
        .filter_map(|candidate| resolve_target(cx.snapshot, cx.principal, candidate))
        .any(|resolved| resolved.group == entry.target);
    if !candidate || !cx.available(&name) {
        return None;
    }
    let mut decision = StrategyDecision::to(name, Cause::SessionAffinityPin);
    if let Some(tier) = &entry.tier {
        decision.params = strategy.tier_params(cx.config, tier);
    }
    decision.tier = entry.tier;
    Some(decision)
}

/// Whether a decision is the stand-in of a classifier that did not answer or a deployment that is
/// down; a session is not pinned to a stand-in, so its next turn classifies again.
pub(super) fn is_stand_in(cause: Cause) -> bool {
    matches!(
        cause,
        Cause::ClassifierFallback
            | Cause::CapabilityClassifierFallback
            | Cause::LlmV2Fallback
            | Cause::DefaultModelFallback
            | Cause::DefaultFallback
            | Cause::HealthFailover
            | Cause::HealthDefaultFallback
    )
}

/// Remembers where the session was routed. A failed write costs the next turn its pin.
pub(super) async fn remember(
    store: &dyn SmartAffinity,
    cx: &SmartCtx<'_>,
    router: ModelGroupId,
    session: &str,
    entry: AffinityEntry,
    ttl: Duration,
) {
    if let Err(error) = store
        .set(router, cx.principal.org, session, &entry, ttl)
        .await
    {
        tracing::warn!(%router, %error, "session affinity write failed");
    }
}
