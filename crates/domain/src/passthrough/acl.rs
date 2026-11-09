//! The per-key route allow and deny lists of a passthrough (design §8.18.7.3 note, plan Task 24).

use std::collections::BTreeSet;

/// A key's lists, from `api_keys.allowed_passthrough_routes` and `denied_passthrough_routes`.
/// An entry is an endpoint path, or `<prefix>/*` for every path below the prefix.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PassthroughRouteAcl {
    /// `None` and an empty set both allow every route.
    pub allowed: Option<BTreeSet<String>>,
    pub denied: BTreeSet<String>,
}

impl PassthroughRouteAcl {
    pub fn from_columns(
        allowed: Option<Vec<String>>,
        denied: Option<Vec<String>>,
    ) -> PassthroughRouteAcl {
        PassthroughRouteAcl {
            allowed: allowed.map(|list| list.into_iter().collect()),
            denied: denied.unwrap_or_default().into_iter().collect(),
        }
    }
}

fn covers(entry: &str, path: &str) -> bool {
    match entry.strip_suffix("/*") {
        Some(prefix) => path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/')),
        None => entry == path,
    }
}

fn listed(set: &BTreeSet<String>, path: &str) -> bool {
    set.iter().any(|entry| covers(entry, path))
}

/// Whether a key with `acl` may use the endpoint registered at `endpoint_path`. A denied route
/// is refused even when the allow list names it.
pub fn permits(acl: &PassthroughRouteAcl, endpoint_path: &str) -> bool {
    if listed(&acl.denied, endpoint_path) {
        return false;
    }
    match &acl.allowed {
        Some(allowed) if !allowed.is_empty() => listed(allowed, endpoint_path),
        _ => true,
    }
}
