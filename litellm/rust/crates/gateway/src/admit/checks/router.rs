//! The router settings router-core does not serve whole: the one it does not read that reaches
//! only the calls for some groups, and the `optional_pre_call_checks` entries it leaves to the host.
//! The settings it serves through a host step are not named here: `Router::reach` reports those
//! steps for each group a request reaches, and `model` names the ones the Rust host does not
//! answer.

use std::collections::BTreeMap;

use litellm_config::{OptionalPreCallCheck, RouterSettings};
use litellm_router_core::pre_call_checks;

/// Whether `optional_pre_call_checks` names a check router-core asks the host to run and that
/// has something to decide for a group the Rust route serves.
pub(super) fn checked_by_the_host(checks: &Option<Vec<OptionalPreCallCheck>>) -> bool {
    checks
        .iter()
        .flatten()
        .any(|check| !pre_call_checks::core_runs(check) && !decides_nothing_here(check))
}

/// `encrypted_content_affinity` pins a turn to the deployment that wrapped its encrypted
/// reasoning. Only the proxy's Responses adapter wraps it, for a model the Rust route does not
/// serve, so `model` sends every group holding that deployment to Python, and the route strips
/// the wrapped blocks it is replayed.
fn decides_nothing_here(check: &OptionalPreCallCheck) -> bool {
    matches!(check, OptionalPreCallCheck::EncryptedContentAffinity)
}

fn pins(affinity: &Option<BTreeMap<String, Vec<OptionalPreCallCheck>>>, group: &str) -> bool {
    affinity
        .as_ref()
        .is_some_and(|groups| groups.contains_key(group))
}

/// The setting router-core does not read that reaches a call for `group`.
pub(super) fn group(settings: &RouterSettings, group: &str) -> Option<Box<str>> {
    let RouterSettings {
        model_group_affinity_config,
        ..
    } = settings;
    set!(
        "router_settings.",
        [],
        by: [model_group_affinity_config => |affinity| pins(affinity, group)]
    )
    .next()
}
