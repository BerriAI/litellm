//! Validation of fallback chains over the whole graph of model groups (design §8.23.18): a group
//! may not name itself, the four kinds of chain together (budget included) may not form a cycle,
//! a global group may only fall back to global groups, and a private group only to its own
//! organization's private groups or to global groups granted to that organization.

use std::collections::{BTreeMap, BTreeSet};

use crate::ids::{ModelGroupId, OrgId};
use crate::router::fallback::FallbackPolicy;

/// The longest chain of one kind, the same bound a request-level fallback list has.
pub const MAX_CHAIN_LEN: usize = 5;

/// Who owns a model group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupOwner {
    Global,
    Org(OrgId),
}

/// The fallback edges stored today: each group to the union of its four chains.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FallbackGraph {
    edges: BTreeMap<ModelGroupId, BTreeSet<ModelGroupId>>,
}

impl FallbackGraph {
    pub fn from_chains<'a>(
        groups: impl IntoIterator<Item = (ModelGroupId, &'a FallbackPolicy)>,
    ) -> FallbackGraph {
        FallbackGraph {
            edges: groups
                .into_iter()
                .map(|(group, chains)| (group, targets(chains)))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FallbackError {
    #[error("a model group cannot fall back to itself")]
    SelfReference,
    /// The groups of the cycle in order, starting and ending at the group being written.
    #[error("the fallback chains form a cycle")]
    Cycle(Vec<ModelGroupId>),
    #[error("model group {0} is not available as a fallback of this group")]
    TargetNotAvailable(ModelGroupId),
}

fn targets(chains: &FallbackPolicy) -> BTreeSet<ModelGroupId> {
    every_target(chains).copied().collect()
}

/// Every target of the four chains, in chain order, repeats included.
pub fn every_target(chains: &FallbackPolicy) -> impl Iterator<Item = &ModelGroupId> {
    chains
        .generic
        .iter()
        .chain(&chains.context_window)
        .chain(&chains.content_policy)
        .chain(&chains.budget)
}

/// Checks `new` as the chains of `group` (owned by `owner`) against `graph`, which holds every
/// group's chains as stored now. `owners` names the owner of a target (`None`: no such live
/// group) and `authorized_to` says whether a global target is granted to an organization.
pub fn check(
    graph: &FallbackGraph,
    group: ModelGroupId,
    owner: GroupOwner,
    new: &FallbackPolicy,
    owners: &dyn Fn(ModelGroupId) -> Option<GroupOwner>,
    authorized_to: &dyn Fn(ModelGroupId, OrgId) -> bool,
) -> Result<(), FallbackError> {
    let wanted = targets(new);
    if wanted.contains(&group) {
        return Err(FallbackError::SelfReference);
    }
    for target in every_target(new) {
        let allowed = match (owner, owners(*target)) {
            (_, None) => false,
            (GroupOwner::Global, Some(target_owner)) => target_owner == GroupOwner::Global,
            (GroupOwner::Org(org), Some(GroupOwner::Global)) => authorized_to(*target, org),
            (GroupOwner::Org(mine), Some(GroupOwner::Org(theirs))) => mine == theirs,
        };
        if !allowed {
            return Err(FallbackError::TargetNotAvailable(*target));
        }
    }
    let mut edges = graph.edges.clone();
    edges.insert(group, wanted.clone());
    for first in &wanted {
        let mut path = vec![group, *first];
        let mut seen = BTreeSet::from([*first]);
        if walk(&edges, group, &mut path, &mut seen) {
            return Err(FallbackError::Cycle(path));
        }
    }
    Ok(())
}

/// Depth-first search from the last element of `path` for `goal`; on success `path` ends at it.
fn walk(
    edges: &BTreeMap<ModelGroupId, BTreeSet<ModelGroupId>>,
    goal: ModelGroupId,
    path: &mut Vec<ModelGroupId>,
    seen: &mut BTreeSet<ModelGroupId>,
) -> bool {
    let Some(&here) = path.last() else {
        return false;
    };
    let Some(next) = edges.get(&here) else {
        return false;
    };
    for target in next {
        if *target == goal {
            path.push(*target);
            return true;
        }
        if seen.insert(*target) {
            path.push(*target);
            if walk(edges, goal, path, seen) {
                return true;
            }
            path.pop();
        }
    }
    false
}

/// The rule of the global routing defaults: every group their fallback chains name is a live
/// global group (`global` lists them). One function for every route that writes the defaults.
pub fn check_defaults(
    chains: &FallbackPolicy,
    global: &BTreeSet<ModelGroupId>,
) -> Result<(), FallbackError> {
    match targets(chains).into_iter().find(|t| !global.contains(t)) {
        Some(target) => Err(FallbackError::TargetNotAvailable(target)),
        None => Ok(()),
    }
}
