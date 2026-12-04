//! `encrypted_content_affinity` (`EncryptedContentAffinityCheck`): a turn that replays encrypted
//! reasoning is served by the deployment that produced it, or by one that can read it back.
//!
//! Encrypted reasoning decrypts only under the account that produced it, so the proxy wraps it
//! behind its deployment's id on the way out, and the host reads that id off the turn replaying it
//! ([`FilterFacts::encrypted_reasoning_origin`]).

mod boundary;

use std::sync::Arc;

use crate::registry::{Deployment, Registry};

use self::boundary::Boundary;
use super::FilterFacts;

/// The `filter` stage (`async_filter_deployments`): nothing is narrowed for a turn that replays no
/// encrypted reasoning. One that does is held to the deployments that can serve it: the origin
/// alone while it is one of them, else the ones sharing its encryption boundary, and all of them
/// when there is none.
pub(super) fn filter(
    registry: &Registry,
    candidates: Vec<Arc<Deployment>>,
    facts: &FilterFacts<'_>,
) -> Vec<Arc<Deployment>> {
    let Some(origin) = facts.encrypted_reasoning_origin else {
        return candidates;
    };
    let untried = untried(candidates, facts);
    if let Some(pinned) = untried.iter().find(|deployment| deployment.id == origin) {
        return vec![Arc::clone(pinned)];
    }
    let peers = peers(registry, origin, &untried);
    if peers.is_empty() { untried } else { peers }
}

/// `_find_deployments_on_same_encryption_boundary`: the deployments of `untried` on the boundary
/// of the deployment `origin` names, which may serve another group.
fn peers(registry: &Registry, origin: &str, untried: &[Arc<Deployment>]) -> Vec<Arc<Deployment>> {
    let Some(origin) = registry.deployment(origin) else {
        return Vec::new();
    };
    let Some(boundary) = Boundary::of(&origin) else {
        return Vec::new();
    };
    untried
        .iter()
        .filter(|deployment| {
            Boundary::of(deployment).is_some_and(|other| boundary.is_shared_with(&other))
        })
        .cloned()
        .collect()
}

/// `untried_candidates`, the deployments that can serve the turn: the candidates of the order
/// level the pick is held to that the request does not exclude, less the ones an attempt already
/// failed on unless that leaves none.
fn untried(candidates: Vec<Arc<Deployment>>, facts: &FilterFacts<'_>) -> Vec<Arc<Deployment>> {
    let in_reach: Vec<Arc<Deployment>> = candidates
        .into_iter()
        .filter(|deployment| {
            facts
                .target_order
                .is_none_or(|order| deployment.order() == Some(order))
                && !facts.excluded_ids.contains(&deployment.id)
        })
        .collect();
    let untried: Vec<Arc<Deployment>> = in_reach
        .iter()
        .filter(|deployment| !facts.skipped_ids.contains(&deployment.id))
        .cloned()
        .collect();
    if untried.is_empty() {
        in_reach
    } else {
        untried
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::registry::DeploymentSpec;

    fn spec(id: &str, order: i64, boundary: Option<&str>) -> DeploymentSpec {
        serde_json::from_value(json!({
            "model_name": "g",
            "litellm_params": {"model": "anthropic/claude", "order": order},
            "model_info": {"id": id, "encrypted_content_boundary": boundary},
        }))
        .unwrap()
    }

    fn deployment(id: &str, order: i64) -> Arc<Deployment> {
        Arc::new(Deployment::from_spec(spec(id, order, None)).unwrap())
    }

    fn declaring(boundary: &str, id: &str, order: i64) -> Arc<Deployment> {
        Arc::new(Deployment::from_spec(spec(id, order, Some(boundary))).unwrap())
    }

    fn owned(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|id| (*id).to_owned()).collect()
    }

    #[rstest]
    #[case::replaying_none(None, None, &[], &[], &["a", "b", "later"])]
    #[case::replaying_a_candidates(Some("b"), None, &[], &[], &["b"])]
    #[case::replaying_another_groups(Some("elsewhere"), None, &[], &[], &["a", "b", "later"])]
    #[case::held_to_the_origins_order(Some("later"), Some(2), &[], &[], &["later"])]
    #[case::held_to_another_order(Some("b"), Some(2), &[], &[], &["later"])]
    #[case::origin_excluded(Some("b"), None, &["b"], &[], &["a", "later"])]
    #[case::origin_failed(Some("b"), None, &[], &["b"], &["a", "later"])]
    #[case::every_candidate_in_reach_failed(Some("b"), Some(1), &[], &["a", "b"], &["b"])]
    #[case::another_groups_and_one_failed(Some("elsewhere"), None, &[], &["a"], &["b", "later"])]
    #[case::another_groups_and_every_one_failed(
        Some("elsewhere"), None, &[], &["a", "b", "later"], &["a", "b", "later"]
    )]
    fn a_turn_replaying_reasoning_is_held_to_the_deployments_that_can_serve_it(
        #[case] origin: Option<&str>,
        #[case] target_order: Option<i64>,
        #[case] excluded: &[&str],
        #[case] failed: &[&str],
        #[case] kept: &[&str],
    ) {
        let (excluded_ids, skipped_ids) = (owned(excluded), owned(failed));
        let candidates = vec![
            deployment("a", 1),
            deployment("b", 1),
            deployment("later", 2),
        ];

        let filtered = filter(
            &Registry::default(),
            candidates,
            &FilterFacts {
                encrypted_reasoning_origin: origin,
                target_order,
                excluded_ids: &excluded_ids,
                skipped_ids: &skipped_ids,
            },
        );

        let ids: Vec<&str> = filtered.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids, kept);
    }

    /// `elsewhere` serves another group, on the boundary `a` and `later` declare.
    #[rstest]
    #[case::every_peer(None, &[], &["a", "later"])]
    #[case::held_to_an_order(Some(2), &[], &["later"])]
    #[case::a_peer_failed(None, &["a"], &["later"])]
    #[case::every_peer_failed(None, &["a", "later"], &["b"])]
    fn a_turn_no_candidate_produced_is_kept_on_its_origins_encryption_boundary(
        #[case] target_order: Option<i64>,
        #[case] failed: &[&str],
        #[case] kept: &[&str],
    ) {
        let registry = Registry::build(
            vec![spec("elsewhere", 1, Some("account"))],
            Default::default(),
            Vec::new(),
        )
        .unwrap();
        let skipped_ids = owned(failed);
        let candidates = vec![
            declaring("account", "a", 1),
            deployment("b", 1),
            declaring("account", "later", 2),
        ];

        let filtered = filter(
            &registry,
            candidates,
            &FilterFacts {
                encrypted_reasoning_origin: Some("elsewhere"),
                target_order,
                excluded_ids: &[],
                skipped_ids: &skipped_ids,
            },
        );

        let ids: Vec<&str> = filtered.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids, kept);
    }
}
