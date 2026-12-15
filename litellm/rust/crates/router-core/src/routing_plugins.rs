//! `Router(plugins=[...])`: the routing-plugin pipeline. The host runs the plugins (live Python
//! objects) in the async pick's pre-routing hook and reports the candidate models they left on
//! the request (`_routing_plugin_candidate_models`); router-core decides which deployments that
//! keeps (`_filter_by_routing_plugin_candidates`) and refuses the paths that never run the
//! pipeline (`_get_available_deployment_unresolved`).

use std::sync::Arc;

use litellm_router_types::RoutingStrategy;

use crate::{
    error::Error,
    host::RouterRequest,
    registry::{Deployment, ResolveKind},
};

/// Whether the router's own strategy has an async selector: the others pick on the sync path
/// even for async callers (`_async_get_available_deployment`).
pub(crate) fn picks_async(strategy: &RoutingStrategy) -> bool {
    matches!(
        strategy,
        RoutingStrategy::UsageBasedV2
            | RoutingStrategy::SimpleShuffle
            | RoutingStrategy::CostBased
            | RoutingStrategy::LatencyBased
            | RoutingStrategy::LeastBusy
    )
}

/// The sync pick never runs the pipeline, so a router with plugins refuses it rather than
/// letting a policy plugin be bypassed. `request` is a pick or a call, never a listing.
pub(crate) fn refuse_sync_pick(
    has_plugins: bool,
    strategy: &RoutingStrategy,
    request: &RouterRequest,
) -> Result<(), Error> {
    if has_plugins
        && request.pass_through.is_none()
        && (!request.pre_routes || !picks_async(strategy))
    {
        return Err(Error::RoutingPluginsNeedAsync);
    }
    Ok(())
}

/// `_filter_by_routing_plugin_candidates`: keep the deployments whose litellm model the plugins
/// left; nothing left is an error, never a fallback to the unfiltered pool. The plugins choose
/// among configured models, so a deployment filled from its own pattern for this request is
/// matched as configured, while a wildcard route's deployments are matched as filled.
pub(crate) fn narrow(
    healthy: Vec<Arc<Deployment>>,
    models: Option<&[String]>,
    kind: ResolveKind,
) -> Result<Vec<Arc<Deployment>>, Error> {
    let Some(models) = models else {
        return Ok(healthy);
    };
    let kept: Vec<Arc<Deployment>> = healthy
        .into_iter()
        .filter(|d| kept_by_plugins(d, models, kind))
        .collect();
    if kept.is_empty() {
        return Err(Error::RoutingPluginsLeftNothing {
            models: models.to_vec(),
        });
    }
    Ok(kept)
}

fn kept_by_plugins(deployment: &Deployment, models: &[String], kind: ResolveKind) -> bool {
    let chosen_as = match (kind, &deployment.filled_from) {
        (ResolveKind::Wildcard, _) | (_, None) => &deployment.params.model,
        (_, Some(configured)) => configured,
    };
    models.contains(chosen_as)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::registry::{DeploymentSpec, filled_deployment};

    fn deployment(id: &str, model: &str) -> Arc<Deployment> {
        let spec: DeploymentSpec = serde_json::from_value(json!({
            "model_name": "g", "litellm_params": {"model": model}, "model_info": {"id": id},
        }))
        .unwrap();
        Arc::new(Deployment::from_spec(spec).unwrap())
    }

    fn ids(deployments: &[Arc<Deployment>]) -> Vec<&str> {
        deployments.iter().map(|d| d.id.as_str()).collect()
    }

    #[rstest]
    fn the_plugins_models_narrow_the_pool() {
        let pool = vec![deployment("a", "openai/a"), deployment("b", "openai/b")];
        let kept = narrow(pool, Some(&["openai/b".to_owned()]), ResolveKind::Group).unwrap();
        assert_eq!(ids(&kept), ["b"]);
    }

    #[rstest]
    #[case::alias_keeping_the_pattern(ResolveKind::Alias, &["openai/*"], &["w"])]
    #[case::alias_keeping_the_plain_model(ResolveKind::Alias, &["openai/gpt-4o"], &["p"])]
    #[case::routing_group_keeping_the_plain_model(ResolveKind::RoutingGroup, &["openai/gpt-4o"], &["p"])]
    #[case::wildcard_route_keeping_the_filled_model(ResolveKind::Wildcard, &["openai/gpt-4o"], &["w", "p"])]
    fn a_filled_wildcard_is_narrowed_by_the_model_the_plugins_chose_from(
        #[case] kind: ResolveKind,
        #[case] models: &[&str],
        #[case] kept: &[&str],
    ) {
        let pool = vec![
            filled_deployment(
                &deployment("w", "openai/*"),
                &["gpt-4o".to_owned()],
                "gpt-4o",
                &[],
            ),
            deployment("p", "openai/gpt-4o"),
        ];
        let models: Vec<String> = models.iter().map(|m| (*m).to_owned()).collect();
        let narrowed = narrow(pool, Some(&models), kind).unwrap();
        assert_eq!(ids(&narrowed), kept);
    }

    #[rstest]
    #[case::keeping_the_first(&["openai/gpt-5.4-nano"], &["nano"])]
    #[case::keeping_the_last(&["openai/gpt-6-luna"], &["luna"])]
    fn deployments_sharing_an_id_are_each_narrowed_by_their_own_model(
        #[case] models: &[&str],
        #[case] kept: &[&str],
    ) {
        let pool = vec![
            Arc::new(Deployment {
                model_name: "nano".to_owned(),
                ..Deployment::clone(&deployment("dup", "openai/gpt-5.4-nano"))
            }),
            Arc::new(Deployment {
                model_name: "luna".to_owned(),
                ..Deployment::clone(&deployment("dup", "openai/gpt-6-luna"))
            }),
        ];
        let models: Vec<String> = models.iter().map(|m| (*m).to_owned()).collect();
        let narrowed = narrow(pool, Some(&models), ResolveKind::Group).unwrap();
        assert_eq!(
            narrowed
                .iter()
                .map(|d| d.model_name.as_str())
                .collect::<Vec<_>>(),
            kept
        );
    }

    #[rstest]
    fn narrowing_to_nothing_is_an_error() {
        let pool = vec![deployment("a", "openai/a")];
        assert!(matches!(
            narrow(pool, Some(&[]), ResolveKind::Group),
            Err(Error::RoutingPluginsLeftNothing { models }) if models.is_empty()
        ));
    }

    #[rstest]
    #[case::async_pick(true, RoutingStrategy::SimpleShuffle, false)]
    #[case::sync_pick(false, RoutingStrategy::SimpleShuffle, true)]
    #[case::v1_strategy(true, RoutingStrategy::UsageBased, true)]
    fn only_the_async_pick_runs_plugins(
        #[case] pre_routes: bool,
        #[case] strategy: RoutingStrategy,
        #[case] refused: bool,
    ) {
        let request = RouterRequest {
            pre_routes,
            ..RouterRequest::default()
        };
        assert_eq!(
            refuse_sync_pick(true, &strategy, &request).is_err(),
            refused
        );
    }
}
