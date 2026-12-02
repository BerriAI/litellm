//! The route table of the passthrough: the built-in routes and the registry, rebuilt as a whole
//! on every hot update (design §8.18.9 "匹配优先级").

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use litellm_domain::ids::OrgId;
use litellm_domain::passthrough::provider::{exact_path, handler_of_prefix, route_of};
use litellm_domain::passthrough::route::{
    HttpMethod, PassthroughRoute, Resolution, RouteWarning, builtin_winner, resolve, warnings,
    with_registry,
};
use litellm_domain::passthrough::usage::Handler;

use super::PassthroughTarget;

/// What the table makes of a request.
#[derive(Debug, Clone)]
pub enum Hit {
    /// Not a registry route: a built-in route or nothing at all.
    Pass,
    Endpoint(Arc<PassthroughTarget>),
}

/// Whose endpoints a lookup considers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Audience {
    /// The gateway-wide endpoints: a caller without a key.
    Global,
    /// The gateway-wide endpoints and those of one organization, the organization's first.
    Org(OrgId),
}

struct View {
    routes: Vec<PassthroughRoute>,
    targets: Vec<Option<Arc<PassthroughTarget>>>,
}

impl View {
    fn build(
        builtin: &[PassthroughRoute],
        targets: Vec<Arc<PassthroughTarget>>,
    ) -> (View, Vec<RouteWarning>) {
        let registry: Vec<PassthroughRoute> = targets.iter().map(|t| t.route.clone()).collect();
        let routes = with_registry(builtin, &registry);
        let warns = warnings(&routes);
        let held = targets.into_iter().map(Some);
        let all = builtin.iter().map(|_| None).chain(held).collect();
        (
            View {
                routes,
                targets: all,
            },
            warns,
        )
    }

    fn resolve(&self, method: HttpMethod, path: &str, builtin_first: bool) -> Hit {
        match resolve(&self.routes, method, path, builtin_first) {
            Resolution::Configured(i) => self
                .targets
                .get(i)
                .cloned()
                .flatten()
                .map_or(Hit::Pass, Hit::Endpoint),
            Resolution::Builtin | Resolution::None => Hit::Pass,
        }
    }
}

struct Registry {
    global: View,
    org_only: View,
    orgs: BTreeMap<OrgId, View>,
}

pub struct RouteTable {
    builtin: Vec<PassthroughRoute>,
    builtin_first: bool,
    state: ArcSwap<Registry>,
}

impl RouteTable {
    pub fn new(builtin: Vec<PassthroughRoute>, builtin_first: bool) -> RouteTable {
        let (global, _) = View::build(&builtin, Vec::new());
        let (org_only, _) = View::build(&[], Vec::new());
        RouteTable {
            builtin,
            builtin_first,
            state: ArcSwap::from_pointee(Registry {
                global,
                org_only,
                orgs: BTreeMap::new(),
            }),
        }
    }

    /// Replaces the registry part of the table with exactly `targets`; a route that is not among
    /// them is gone. Returns what cannot take effect as written.
    pub fn replace(&self, targets: Vec<Arc<PassthroughTarget>>) -> Vec<RouteWarning> {
        let (global_targets, org_targets): (Vec<_>, Vec<_>) =
            targets.iter().cloned().partition(|t| t.org.is_none());
        let owners: BTreeSet<OrgId> = org_targets.iter().filter_map(|t| t.org).collect();
        let orgs = owners
            .into_iter()
            .map(|org| {
                let own = org_targets.iter().filter(|t| t.org == Some(org)).cloned();
                let ordered = own.chain(global_targets.iter().cloned()).collect();
                (org, View::build(&self.builtin, ordered).0)
            })
            .collect();
        let (_, org_warns) = View::build(&self.builtin, org_targets.clone());
        let (org_only, _) = View::build(&[], org_targets);
        let (global, global_warns) = View::build(&self.builtin, global_targets);
        let warns = global_warns.into_iter().chain(org_warns).collect();
        self.state.store(Arc::new(Registry {
            global,
            org_only,
            orgs,
        }));
        warns
    }

    /// Whether an endpoint of some organization serves `method` `path`. Only a hint that the
    /// caller must be authenticated before the table can answer; it never admits a request.
    pub fn org_candidate(&self, method: HttpMethod, path: &str) -> bool {
        let state = self.state.load();
        matches!(
            state.org_only.resolve(method, path, false),
            Hit::Endpoint(_)
        )
    }

    /// The provider whose built-in route (the wildcard of its prefix, or the one path a provider
    /// serves alone) is the most specific built-in route of `method` `path`. A path the gateway
    /// serves itself is not one.
    pub fn provider(&self, method: HttpMethod, path: &str) -> Option<Handler> {
        let winner = builtin_winner(&self.builtin, method, path)?;
        if winner.include_subpath {
            handler_of_prefix(&winner.path)
        } else {
            route_of(&winner.path)
                .filter(|(handler, _)| exact_path(*handler).is_some())
                .map(|(handler, _)| handler)
        }
    }

    pub fn lookup(&self, method: HttpMethod, path: &str, audience: Audience) -> Hit {
        let state = self.state.load();
        let view = match audience {
            Audience::Global => &state.global,
            Audience::Org(org) => state.orgs.get(&org).unwrap_or(&state.global),
        };
        view.resolve(method, path, self.builtin_first)
    }
}
