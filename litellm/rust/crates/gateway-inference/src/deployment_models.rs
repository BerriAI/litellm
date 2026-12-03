use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};

use litellm_llms::anthropic::model_capabilities::deployment_model;
use litellm_model_catalog::{Catalog, CostMap, DeploymentModel};
use litellm_router_core::Deployment;
use parking_lot::Mutex;

/// Each deployment's model, resolved once for the cost map it was resolved against. A deployment
/// a config change rebuilt, or a newly installed cost map, resolves it again.
#[derive(Default)]
pub(crate) struct DeploymentModels {
    resolved: Mutex<HashMap<String, Resolved>>,
}

struct Resolved {
    deployment: Weak<Deployment>,
    cost_map: Weak<CostMap>,
    model: Arc<DeploymentModel>,
}

impl Resolved {
    /// A held `Weak` keeps its allocation, so an equal address is the same deployment and cost map.
    fn is_for(&self, deployment: &Arc<Deployment>, cost_map: &Arc<CostMap>) -> bool {
        self.deployment.as_ptr() == Arc::as_ptr(deployment)
            && self.cost_map.as_ptr() == Arc::as_ptr(cost_map)
    }
}

impl DeploymentModels {
    pub(crate) fn get(
        &self,
        deployment: &Arc<Deployment>,
        cost_map: &Arc<CostMap>,
    ) -> Arc<DeploymentModel> {
        let cached = self
            .resolved
            .lock()
            .get(&deployment.id)
            .filter(|resolved| resolved.is_for(deployment, cost_map))
            .map(|resolved| resolved.model.clone());
        if let Some(model) = cached {
            return model;
        }
        let model = Arc::new(resolve(deployment, cost_map.catalog()));
        self.resolved.lock().insert(
            deployment.id.clone(),
            Resolved {
                deployment: Arc::downgrade(deployment),
                cost_map: Arc::downgrade(cost_map),
                model: model.clone(),
            },
        );
        model
    }
}

pub(crate) fn resolve(deployment: &Deployment, catalog: &Catalog) -> DeploymentModel {
    let params = &deployment.params;
    let model = deployment_model(
        catalog,
        &params.model,
        params.custom_llm_provider.as_deref(),
        &deployment.model_info.raw,
    );
    if !model.refused.is_empty() {
        tracing::warn!(
            deployment = %deployment.id,
            refused = ?model.refused,
            "the deployment's model_info does not read as a cost map row, so its model reads the cost map alone"
        );
    }
    model
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use litellm_model_catalog::CostMap;
    use rstest::rstest;
    use serde_json::json;

    use super::DeploymentModels;
    use crate::test_support::deployment;

    #[rstest]
    fn a_deployment_resolves_once_per_cost_map() {
        let models = DeploymentModels::default();
        let deployment = deployment(
            json!({"model": "anthropic/claude-unlisted-9"}),
            json!({"supports_reasoning": true}),
        );
        let cost_map = Arc::new(CostMap::from_bundled());
        let reinstalled = Arc::new(CostMap::from_bundled());

        let first = models.get(&deployment, &cost_map);

        assert_eq!(
            (
                Arc::ptr_eq(&first, &models.get(&deployment, &cost_map)),
                Arc::ptr_eq(&first, &models.get(&deployment, &reinstalled)),
                first.declared_flag("supports_reasoning"),
            ),
            (true, false, Some(true))
        );
    }

    #[rstest]
    fn a_rebuilt_deployment_resolves_its_new_model_info() {
        let models = DeploymentModels::default();
        let cost_map = Arc::new(CostMap::from_bundled());
        let before = deployment(
            json!({"model": "anthropic/claude-unlisted-9"}),
            json!({"id": "d1", "supports_reasoning": true}),
        );
        let after = deployment(
            json!({"model": "anthropic/claude-unlisted-9"}),
            json!({"id": "d1", "supports_reasoning": false}),
        );
        models.get(&before, &cost_map);

        assert_eq!(
            models
                .get(&after, &cost_map)
                .declared_flag("supports_reasoning"),
            Some(false)
        );
    }
}
