//! `encrypted_content_affinity` (`EncryptedContentAffinityCheck`): a turn that replays encrypted
//! reasoning is served by the deployment that produced it.
//!
//! Encrypted reasoning decrypts only under the account that produced it, so the proxy wraps it
//! behind its deployment's id on the way out, and the host reads that id off the turn replaying it
//! ([`FilterFacts::encrypted_reasoning_origin`]).

use std::sync::Arc;

use crate::registry::Deployment;

use super::FilterFacts;

/// The `filter` stage (`async_filter_deployments`): nothing is narrowed for a turn that replays no
/// encrypted reasoning. One that does is held to the deployments that can serve it, and to the
/// origin alone while it is one of them.
pub(super) fn filter(
    candidates: Vec<Arc<Deployment>>,
    facts: &FilterFacts<'_>,
) -> Vec<Arc<Deployment>> {
    let Some(origin) = facts.encrypted_reasoning_origin else {
        return candidates;
    };
    let untried = untried(candidates, facts);
    match untried.iter().find(|deployment| deployment.id == origin) {
        Some(pinned) => vec![Arc::clone(pinned)],
        None => untried,
    }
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

    fn deployment(id: &str, order: i64) -> Arc<Deployment> {
        let spec: DeploymentSpec = serde_json::from_value(json!({
            "model_name": "g",
            "litellm_params": {"model": "anthropic/claude", "order": order},
            "model_info": {"id": id},
        }))
        .unwrap();
        Arc::new(Deployment::from_spec(spec).unwrap())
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
        let owned = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
        let (excluded_ids, skipped_ids) = (owned(excluded), owned(failed));
        let candidates = vec![
            deployment("a", 1),
            deployment("b", 1),
            deployment("later", 2),
        ];

        let filtered = filter(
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
}
