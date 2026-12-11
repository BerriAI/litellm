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
    registry::{Deployment, Registry},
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
/// left, as filled for this request or as configured, since the plugins see the configured
/// models; nothing left is an error, never a fallback to the unfiltered pool.
pub(crate) fn narrow(
    healthy: Vec<Arc<Deployment>>,
    models: Option<&[String]>,
    registry: &Registry,
) -> Result<Vec<Arc<Deployment>>, Error> {
    let Some(models) = models else {
        return Ok(healthy);
    };
    let kept: Vec<Arc<Deployment>> = healthy
        .into_iter()
        .filter(|d| {
            models.contains(&d.params.model)
                || registry
                    .deployment(&d.id)
                    .is_some_and(|configured| models.contains(&configured.params.model))
        })
        .collect();
    if kept.is_empty() {
        return Err(Error::RoutingPluginsLeftNothing {
            models: models.to_vec(),
        });
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::registry::DeploymentSpec;

    fn deployment(id: &str, model: &str) -> Arc<Deployment> {
        let spec: DeploymentSpec = serde_json::from_value(json!({
            "model_name": "g", "litellm_params": {"model": model}, "model_info": {"id": id},
        }))
        .unwrap();
        Arc::new(Deployment::from_spec(spec).unwrap())
    }

    fn registry(entries: serde_json::Value) -> Registry {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(entries).unwrap();
        Registry::build(specs, std::collections::BTreeMap::new(), Vec::new()).unwrap()
    }

    #[rstest]
    fn the_plugins_models_narrow_the_pool() {
        let pool = vec![deployment("a", "openai/a"), deployment("b", "openai/b")];
        let kept = narrow(pool, Some(&["openai/b".to_owned()]), &registry(json!([]))).unwrap();
        assert_eq!(
            kept.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
            ["b"]
        );
    }

    #[rstest]
    #[case::configured_pattern_kept(&["openai/*"], &["w"])]
    #[case::filled_model_kept(&["openai/gpt-4o"], &["w"])]
    #[case::pattern_dropped(&["openai/b"], &["b"])]
    fn a_filled_wildcard_is_narrowed_by_its_configured_model(
        #[case] models: &[&str],
        #[case] kept: &[&str],
    ) {
        let registry = registry(json!([
            {"model_name": "gpt-*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "w"}},
            {"model_name": "b", "litellm_params": {"model": "openai/b"}, "model_info": {"id": "b"}},
        ]));
        let pool = vec![
            deployment("w", "openai/gpt-4o"),
            deployment("b", "openai/b"),
        ];
        let models: Vec<String> = models.iter().map(|m| (*m).to_owned()).collect();
        let narrowed = narrow(pool, Some(&models), &registry).unwrap();
        assert_eq!(
            narrowed.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
            kept
        );
    }

    #[rstest]
    fn narrowing_to_nothing_is_an_error() {
        let pool = vec![deployment("a", "openai/a")];
        assert!(matches!(
            narrow(pool, Some(&[]), &registry(json!([]))),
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
