//! Fallback chain validation over the whole graph of model groups (plan P10 Task 18; design
//! §8.23.18).

use std::collections::{BTreeMap, BTreeSet};

use litellm_domain::admin::fallback_graph::{
    FallbackError, FallbackGraph, GroupOwner, check, check_defaults,
};
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_domain::router::fallback::FallbackPolicy;
use ulid::Ulid;

fn group() -> ModelGroupId {
    ModelGroupId::new(Ulid::new())
}

fn org() -> OrgId {
    OrgId::new(Ulid::new())
}

fn generic(targets: &[ModelGroupId]) -> FallbackPolicy {
    FallbackPolicy {
        generic: targets.to_vec(),
        ..FallbackPolicy::default()
    }
}

fn context_window(targets: &[ModelGroupId]) -> FallbackPolicy {
    FallbackPolicy {
        context_window: targets.to_vec(),
        ..FallbackPolicy::default()
    }
}

fn content_policy(targets: &[ModelGroupId]) -> FallbackPolicy {
    FallbackPolicy {
        content_policy: targets.to_vec(),
        ..FallbackPolicy::default()
    }
}

/// The world a case runs in: each group's owner, its stored chains and the grants.
struct World {
    owners: BTreeMap<ModelGroupId, GroupOwner>,
    chains: BTreeMap<ModelGroupId, FallbackPolicy>,
    grants: Vec<(ModelGroupId, OrgId)>,
}

impl World {
    fn new(groups: &[(ModelGroupId, GroupOwner)]) -> World {
        World {
            owners: groups.iter().copied().collect(),
            chains: BTreeMap::new(),
            grants: Vec::new(),
        }
    }

    fn check(&self, group: ModelGroupId, new: &FallbackPolicy) -> Result<(), FallbackError> {
        let graph = FallbackGraph::from_chains(self.chains.iter().map(|(id, c)| (*id, c)));
        check(
            &graph,
            group,
            self.owners[&group],
            new,
            &|target| self.owners.get(&target).copied(),
            &|target, org| self.grants.contains(&(target, org)),
        )
    }
}

#[test]
fn self_reference_cycle_and_ownership_rules() {
    let (a, b, c) = (group(), group(), group());
    let global = GroupOwner::Global;
    let mut world = World::new(&[(a, global), (b, global), (c, global)]);

    // A group cannot name itself, in any of the three chains.
    assert_eq!(
        world.check(a, &generic(&[a])),
        Err(FallbackError::SelfReference)
    );
    assert_eq!(
        world.check(a, &context_window(&[b, a])),
        Err(FallbackError::SelfReference)
    );

    // Two nodes: b already falls back to a, so a to b closes the cycle.
    world.chains.insert(b, generic(&[a]));
    assert!(matches!(
        world.check(a, &generic(&[b])),
        Err(FallbackError::Cycle(path)) if path == vec![a, b, a]
    ));

    // Three nodes across the three kinds of chain: a -> b (generic), b -> c (content policy),
    // and c -> a (context window) closes the loop.
    world.chains.clear();
    world.chains.insert(a, generic(&[b]));
    world.chains.insert(b, content_policy(&[c]));
    assert!(matches!(
        world.check(c, &context_window(&[a])),
        Err(FallbackError::Cycle(path)) if path == vec![c, a, b, c]
    ));

    // Ownership.
    let (x, y) = (org(), org());
    let (private_x, private_x2, private_y) = (group(), group(), group());
    let (global_granted, global_plain, global_owner) = (group(), group(), group());
    let mut owned = World::new(&[
        (private_x, GroupOwner::Org(x)),
        (private_x2, GroupOwner::Org(x)),
        (private_y, GroupOwner::Org(y)),
        (global_granted, global),
        (global_plain, global),
        (global_owner, global),
    ]);
    assert_eq!(
        owned.check(global_owner, &generic(&[private_x])),
        Err(FallbackError::TargetNotAvailable(private_x)),
        "a global group never falls back to a private one"
    );
    assert_eq!(
        owned.check(private_x, &generic(&[private_y])),
        Err(FallbackError::TargetNotAvailable(private_y)),
        "a private group never falls back to another organization's group"
    );
    assert_eq!(
        owned.check(private_x, &generic(&[global_plain])),
        Err(FallbackError::TargetNotAvailable(global_plain)),
        "a global group that was not granted to the organization is not available"
    );
    let unknown = group();
    assert_eq!(
        owned.check(private_x, &generic(&[unknown])),
        Err(FallbackError::TargetNotAvailable(unknown)),
        "a group that does not exist is not available"
    );
    owned.grants.push((global_granted, x));
    assert_eq!(owned.check(private_x, &generic(&[global_granted])), Ok(()));
    assert_eq!(owned.check(private_x, &generic(&[private_x2])), Ok(()));
    assert_eq!(
        owned.check(global_owner, &generic(&[global_plain, global_granted])),
        Ok(())
    );
}

#[test]
fn long_acyclic_chain_is_accepted() {
    let groups: Vec<ModelGroupId> = (0..40).map(|_| group()).collect();
    let mut world = World::new(
        &groups
            .iter()
            .map(|g| (*g, GroupOwner::Global))
            .collect::<Vec<_>>(),
    );
    for pair in groups.windows(2) {
        world.chains.insert(pair[0], generic(&[pair[1]]));
    }
    // A diamond that joins the chain again is not a cycle.
    assert_eq!(
        world.check(groups[0], &generic(&[groups[1], groups[10], groups[39]])),
        Ok(())
    );
    // The last group may not point back at the first.
    assert!(matches!(
        world.check(groups[39], &generic(&[groups[0]])),
        Err(FallbackError::Cycle(path)) if path.len() == 41
    ));
}

fn budget(targets: &[ModelGroupId]) -> FallbackPolicy {
    FallbackPolicy {
        budget: targets.to_vec(),
        ..FallbackPolicy::default()
    }
}

/// Design §8.3 and §8.23.18, ruling 126: the budget chain is checked like the other three: it may
/// not name its own group, it closes cycles with the other chains, it only names groups its owner
/// may use, and the global defaults may only name live global groups in it.
#[test]
fn a_budget_chain_is_checked_like_the_other_chains() {
    let (a, b) = (group(), group());
    let mut world = World::new(&[(a, GroupOwner::Global), (b, GroupOwner::Global)]);
    assert_eq!(
        world.check(a, &budget(&[a])),
        Err(FallbackError::SelfReference)
    );
    world.chains.insert(b, generic(&[a]));
    assert!(matches!(
        world.check(a, &budget(&[b])),
        Err(FallbackError::Cycle(path)) if path == vec![a, b, a]
    ));
    world.chains.clear();
    world.chains.insert(b, budget(&[a]));
    assert!(matches!(
        world.check(a, &generic(&[b])),
        Err(FallbackError::Cycle(path)) if path == vec![a, b, a]
    ));

    let x = org();
    let (private, global_plain) = (group(), group());
    let owned = World::new(&[
        (private, GroupOwner::Org(x)),
        (global_plain, GroupOwner::Global),
    ]);
    assert_eq!(
        owned.check(private, &budget(&[global_plain])),
        Err(FallbackError::TargetNotAvailable(global_plain)),
        "a global group not granted to the organization is not a budget fallback either"
    );
    assert_eq!(
        owned.check(global_plain, &budget(&[private])),
        Err(FallbackError::TargetNotAvailable(private)),
        "a global group never falls back to a private one on a budget refusal"
    );
    assert_eq!(
        check_defaults(&budget(&[private]), &BTreeSet::from([global_plain])),
        Err(FallbackError::TargetNotAvailable(private))
    );
    assert_eq!(
        check_defaults(&budget(&[global_plain]), &BTreeSet::from([global_plain])),
        Ok(())
    );
}
