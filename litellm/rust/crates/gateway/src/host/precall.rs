//! The facts `enable_pre_call_checks` decides by (`litellm/router_rust/steps/precall.py`): each
//! candidate's context window as `get_router_model_info` merges it, its own
//! `model_info.max_input_tokens` over the cost map's, and the tokens of the prompt the route
//! hands over, as [`prompt_estimate`](crate::prompt_estimate) estimates them. router-core decides
//! with them, and a route that hands over no prompt is held to no window.
//!
//! The estimate is a stand-in for the provider's tokenizer, so router-core keeps a deployment it
//! overflows by up to twice its window for the provider to judge, as it keeps Python's stand-in
//! count. A window the deployment's own `model_info.max_input_tokens` caps below the cost map's is
//! the operator's limit and holds exactly, as Python's `_ModelInfoRead.caps_below_catalog` reads it.
//!
//! A deployment's window depends on the deployment and the cost map alone, so [`ContextWindows`] reads
//! each one once at boot. A call and `admit` read that one table, and so hold to the same window.
//!
//! Region and params are decided in router-core (`precall/region.rs`, `precall/params.rs`), and
//! this host reports neither, as [`ALLOWED_MODEL_REGION`] and [`REQUESTED_PARAMS`] say why.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use futures_util::future;
use litellm_gateway_inference::routing::Prompt;
use litellm_model_catalog::Catalog;
use litellm_router_core::{
    Deployment,
    model_info::{RouterModelInfoQuery, router_model_info},
    precall::{DeploymentFacts, PreCallFacts},
    registry::ModelInfo,
};
use serde_json::{Map, Value};
use tokio::sync::OnceCell;

use super::model_info::RustModelInfoHost;
use crate::prompt_estimate::{Countable, SystemBlock};

/// A deployment's context window, and whether its own `model_info.max_input_tokens` caps it below
/// the cost map's.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Window {
    limit: i64,
    capped: bool,
}

/// The context window of each deployment the router was built with.
#[derive(Default)]
pub struct ContextWindows {
    by_deployment: HashMap<String, Window>,
    /// The model group of each deployment no window was read for.
    windowless: HashSet<String>,
}

impl ContextWindows {
    pub(crate) async fn read(catalog: &Catalog, deployments: &[Arc<Deployment>]) -> Self {
        let read = future::join_all(
            deployments
                .iter()
                .map(async |deployment| (deployment, window(catalog, deployment).await)),
        )
        .await;
        Self {
            by_deployment: read
                .iter()
                .filter_map(|(deployment, window)| Some((deployment.id.clone(), (*window)?)))
                .collect(),
            windowless: read
                .iter()
                .filter(|(_, window)| window.is_none())
                .map(|(deployment, _)| deployment.model_name.clone())
                .collect(),
        }
    }

    fn of(&self, deployment: &Deployment) -> Option<Window> {
        self.by_deployment.get(&deployment.id).copied()
    }

    /// Whether a window was read for every deployment of `group`.
    pub(crate) fn cover(&self, group: &str) -> bool {
        !self.windowless.contains(group)
    }
}

async fn window(catalog: &Catalog, deployment: &Deployment) -> Option<Window> {
    let limit = merged_window(catalog, deployment).await?;
    let capped = match without_own_window(deployment) {
        Some(uncapped) => merged_window(catalog, &uncapped)
            .await
            .is_some_and(|cost_maps| limit < cost_maps),
        None => false,
    };
    Some(Window { limit, capped })
}

fn without_own_window(deployment: &Deployment) -> Option<Deployment> {
    let raw = &deployment.model_info.raw;
    raw.contains_key("max_input_tokens").then(|| Deployment {
        model_info: ModelInfo {
            raw: raw
                .iter()
                .filter(|(key, _)| *key != "max_input_tokens")
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            ..deployment.model_info.clone()
        },
        ..deployment.clone()
    })
}

/// `_deployment_max_input_tokens`: the merged context window, or `None` when there is none or the
/// deployment cannot be resolved.
async fn merged_window(catalog: &Catalog, deployment: &Deployment) -> Option<i64> {
    merged_info(catalog, deployment)
        .await?
        .get("max_input_tokens")?
        .as_i64()
}

/// `get_router_model_info` for `deployment`: its own `model_info` over the cost map's row, or
/// `None` when the deployment cannot be resolved.
pub(super) async fn merged_info(
    catalog: &Catalog,
    deployment: &Deployment,
) -> Option<Map<String, Value>> {
    let base_model = |named: Option<&Value>| named.cloned().unwrap_or(Value::Null);
    let query = RouterModelInfoQuery {
        deployment_id: Value::String(deployment.id.clone()),
        model_info_base_model: base_model(deployment.model_info.raw.get("base_model")),
        params_base_model: base_model(deployment.raw_params.get("base_model")),
        params_model: deployment.params.model.clone(),
        extra_base_model: base_model(deployment.params.extra.get("base_model")),
        received_model_name: deployment.model_name.clone(),
    };
    let host = RustModelInfoHost {
        catalog,
        deployment,
    };
    match router_model_info(&host, &query).await {
        Ok(merged) => Some(merged?.info),
        Err(error) => {
            tracing::debug!(%error, id = %deployment.id, "the deployment's model info is not read");
            None
        }
    }
}

/// The estimate runs off the event loop, since it tokenizes the whole prompt.
async fn tokens(prompt: &Prompt<'_>) -> Option<i64> {
    let countable = Countable::of(prompt, SystemBlock::Counted)?;
    tokio::task::spawn_blocking(move || countable.tokens())
        .await
        .ok()
        .flatten()
}

/// No region. Only the request's end user sets `allowed_model_region`, and the gateway reads no
/// end user yet, so the region stage is not wired here. `admit` sends a key that carries a region
/// to Python.
const ALLOWED_MODEL_REGION: Option<Value> = None;

/// No requested param. `response_format` is the one param the check filters on, and `admit`
/// sends a body that names it to Python, so no Rust call sends one.
const REQUESTED_PARAMS: Vec<String> = Vec::new();

/// The facts for one call. Its prompt is the same on every retry and fallback, so it is counted
/// once into `counted`, and only when a candidate has a window to hold it to.
pub(super) async fn facts(
    windows: &ContextWindows,
    prompt: Option<Prompt<'_>>,
    counted: &OnceCell<Option<i64>>,
    candidates: &[Arc<Deployment>],
) -> PreCallFacts {
    let Some(prompt) = prompt else {
        return PreCallFacts::default();
    };
    let has_window = candidates
        .iter()
        .any(|deployment| windows.of(deployment).is_some());
    let input_tokens = if has_window {
        *counted.get_or_init(|| tokens(&prompt)).await
    } else {
        None
    };
    PreCallFacts {
        has_input: true,
        countable: true,
        allowed_model_region: ALLOWED_MODEL_REGION,
        requested_params: REQUESTED_PARAMS,
        deployments: candidates
            .iter()
            .map(|deployment| {
                let window = windows.of(deployment);
                let facts = DeploymentFacts {
                    max_input_tokens: window.map(|window| window.limit),
                    input_tokens,
                    estimated: window.is_some_and(|window| !window.capped),
                    ..DeploymentFacts::default()
                };
                (deployment.id.clone(), facts)
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use litellm_router_core::DeploymentSpec;
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    const COST_MAP: &[u8] = br#"{"listed-model": {"litellm_provider": "anthropic", "mode": "chat", "max_input_tokens": 5000}}"#;

    #[rstest]
    #[case::its_own_capping_the_cost_maps(
        "anthropic/listed-model",
        json!({"max_input_tokens": 100}),
        Some((100, true))
    )]
    #[case::its_own_above_the_cost_maps(
        "anthropic/listed-model",
        json!({"max_input_tokens": 9000}),
        Some((9000, false))
    )]
    #[case::the_cost_maps("anthropic/listed-model", json!({}), Some((5000, false)))]
    #[case::its_own_for_a_model_the_cost_map_does_not_list(
        "anthropic/in-house-9",
        json!({"max_input_tokens": 100}),
        Some((100, false))
    )]
    #[case::none_for_a_model_the_cost_map_does_not_list("anthropic/in-house-9", json!({}), None)]
    #[tokio::test]
    async fn a_deployments_window_is(
        #[case] model: &str,
        #[case] model_info: Value,
        #[case] expected: Option<(i64, bool)>,
    ) {
        let catalog = Catalog::parse(COST_MAP).unwrap().value;
        let spec: DeploymentSpec = serde_json::from_value(json!({
            "model_name": "claude",
            "litellm_params": {"model": model},
            "model_info": model_info,
        }))
        .unwrap();
        let deployment = Deployment::from_spec(spec).unwrap();

        assert_eq!(
            window(&catalog, &deployment)
                .await
                .map(|window| (window.limit, window.capped)),
            expected
        );
    }

    const BEDROCK_COST_MAP: &[u8] = br#"{
        "anthropic.claude-x-v1:0": {"litellm_provider": "bedrock", "mode": "chat", "max_input_tokens": 5000},
        "us.anthropic.claude-x-v1:0": {"litellm_provider": "bedrock", "mode": "chat", "max_input_tokens": 9000},
        "anthropic.claude-y-v1:0": {"litellm_provider": "bedrock", "mode": "chat", "max_input_tokens": 9000}
    }"#;

    #[rstest]
    #[case::widened_by_a_cross_region_profile_of_its_model("us.anthropic.claude-x-v1:0", 9000)]
    #[case::kept_under_a_base_model_naming_another_model("anthropic.claude-y-v1:0", 5000)]
    #[tokio::test]
    async fn a_bedrock_deployments_window_is(#[case] base_model: &str, #[case] expected: i64) {
        let catalog = Catalog::parse(BEDROCK_COST_MAP).unwrap().value;
        let spec: DeploymentSpec = serde_json::from_value(json!({
            "model_name": "claude",
            "litellm_params": {"model": "bedrock/anthropic.claude-x-v1:0"},
            "model_info": {"base_model": base_model},
        }))
        .unwrap();
        let deployment = Deployment::from_spec(spec).unwrap();

        assert_eq!(
            window(&catalog, &deployment)
                .await
                .map(|window| window.limit),
            Some(expected)
        );
    }
}
