//! Each deployment's [`MessagesShaping`], worked out once for the cost map it was read over. Working
//! it out reads the model's cost map row and matches the capability rules, which costs far more
//! than a call's clone of the result.

use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};

use litellm_inference_messages::MessagesShaping;
use litellm_model_catalog::CostMap;
use litellm_router_core::Deployment;
use parking_lot::Mutex;

/// Kept by deployment id, and only while the router serves that very deployment over that very
/// cost map, so an edited deployment or a new cost map is read again.
#[derive(Default)]
pub(crate) struct DeploymentShapings(Mutex<HashMap<String, Kept>>);

struct Kept {
    deployment: Weak<Deployment>,
    cost_map: Weak<CostMap>,
    shaping: Arc<MessagesShaping>,
}

impl DeploymentShapings {
    pub(crate) fn get_or_read(
        &self,
        deployment: &Arc<Deployment>,
        cost_map: &Arc<CostMap>,
        read: impl FnOnce(&Deployment, &CostMap) -> MessagesShaping,
    ) -> Arc<MessagesShaping> {
        if let Some(kept) = self.0.lock().get(&deployment.id)
            && std::ptr::eq(kept.deployment.as_ptr(), Arc::as_ptr(deployment))
            && std::ptr::eq(kept.cost_map.as_ptr(), Arc::as_ptr(cost_map))
        {
            return kept.shaping.clone();
        }
        let shaping = Arc::new(read(deployment, cost_map));
        let mut kept = self.0.lock();
        kept.retain(|_, kept| kept.deployment.strong_count() > 0);
        kept.insert(
            deployment.id.clone(),
            Kept {
                deployment: Arc::downgrade(deployment),
                cost_map: Arc::downgrade(cost_map),
                shaping: shaping.clone(),
            },
        );
        shaping
    }
}

#[cfg(test)]
mod tests {
    use litellm_inference_messages::MessagesSettings;
    use litellm_model_catalog::IntegrityLimits;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support;

    fn named(name: &str) -> Arc<Deployment> {
        test_support::deployment(
            json!({"model": "anthropic/claude"}),
            json!({"id": "one", "name": name}),
        )
    }

    fn listing(model: &str) -> Arc<CostMap> {
        let body = json!({model: {"litellm_provider": "anthropic"}}).to_string();
        Arc::new(CostMap::read(body.as_bytes(), None, IntegrityLimits::UNCHECKED).unwrap())
    }

    fn shaped_by(deployment: &Deployment, cost_map: &CostMap) -> MessagesShaping {
        let name = deployment.model_info.raw["name"].as_str().unwrap();
        let listed = cost_map.catalog().model_names().next().unwrap();
        MessagesShaping {
            settings: MessagesSettings {
                base_model: Some(format!("{name} over {listed}")),
                ..MessagesSettings::default()
            },
            ..MessagesShaping::default()
        }
    }

    #[rstest]
    #[case::the_same_deployment_and_cost_map(false, false, "old over old")]
    #[case::an_edited_deployment(true, false, "new over old")]
    #[case::a_new_cost_map(false, true, "old over new")]
    fn a_shaping_follows_its_deployment_and_the_cost_map(
        #[case] edited: bool,
        #[case] refreshed: bool,
        #[case] expected: &str,
    ) {
        let shapings = DeploymentShapings::default();
        let (deployment, cost_map) = (named("old"), listing("old"));
        shapings.get_or_read(&deployment, &cost_map, shaped_by);

        let deployment = if edited { named("new") } else { deployment };
        let cost_map = if refreshed { listing("new") } else { cost_map };
        let shaping = shapings.get_or_read(&deployment, &cost_map, shaped_by);

        assert_eq!(shaping.settings.base_model.as_deref(), Some(expected));
    }
}
