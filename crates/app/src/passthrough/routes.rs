//! The route table of the passthrough: the built-in routes and the registry, rebuilt as a whole
//! on every hot update (design §8.18.9 "匹配优先级").

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use litellm_domain::ids::OrgId;
use litellm_domain::passthrough::route::{
    HttpMethod, PassthroughRoute, Resolution, RouteWarning, resolve, warnings, with_registry,
};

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
    /// Every endpoint: used before the caller is known.
    Anyone,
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
    anyone: View,
    global: View,
    orgs: BTreeMap<OrgId, View>,
}

pub struct RouteTable {
    builtin: Vec<PassthroughRoute>,
    builtin_first: bool,
    state: ArcSwap<Registry>,
}

impl RouteTable {
    pub fn new(builtin: Vec<PassthroughRoute>, builtin_first: bool) -> RouteTable {
        let (anyone, _) = View::build(&builtin, Vec::new());
        let (global, _) = View::build(&builtin, Vec::new());
        RouteTable {
            builtin,
            builtin_first,
            state: ArcSwap::from_pointee(Registry {
                anyone,
                global,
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
        let anyone_order = org_targets
            .iter()
            .chain(global_targets.iter())
            .cloned()
            .collect();
        let (anyone, warns) = View::build(&self.builtin, anyone_order);
        let (global, _) = View::build(&self.builtin, global_targets);
        self.state.store(Arc::new(Registry {
            anyone,
            global,
            orgs,
        }));
        warns
    }

    pub fn lookup(&self, method: HttpMethod, path: &str, audience: Audience) -> Hit {
        let state = self.state.load();
        let view = match audience {
            Audience::Anyone => &state.anyone,
            Audience::Global => &state.global,
            Audience::Org(org) => state.orgs.get(&org).unwrap_or(&state.global),
        };
        view.resolve(method, path, self.builtin_first)
    }
}
