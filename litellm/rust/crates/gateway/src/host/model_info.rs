use litellm_core_utils::get_llm_provider_logic::get_custom_llm_provider;
use litellm_model_catalog::{Catalog, CatalogReads, ModelInfoOf};
use litellm_router_core::{Deployment, Error, RegistryHost, host::ModelInfoLookup};
use serde_json::{Map, Value, json};

/// The reads one deployment's `get_router_model_info` makes, answered from `catalog` and the
/// deployment. Which model a wildcard's pattern routed a name to and the limits a background
/// refresh discovered are not known here, so those two answer nothing, and the group-info reads
/// are never made by this merge.
pub(super) struct RustModelInfoHost<'a> {
    pub(super) catalog: &'a Catalog,
    pub(super) deployment: &'a Deployment,
}

fn unmapped_model_error(model: &str) -> Error {
    Error::ModelInfo {
        exception: "Exception",
        detail: format!("This model isn't mapped yet. model={model}"),
    }
}

impl RustModelInfoHost<'_> {
    /// `get_model_info(model=...)` over the names it tries, with whether a generalization rule
    /// made the row. The deployment's own model always has a row, since Python's router registers
    /// it into the cost map when it adds the deployment, and that row holds no window of its own.
    fn row(&self, model: &str) -> Option<(Map<String, Value>, bool)> {
        let named = get_custom_llm_provider(model, None);
        let reads = CatalogReads::new(self.catalog, self.catalog.capability_rules());
        let found = reads.model_info_of(model, named.map(|named| named.custom_llm_provider));
        let (key, generalized) = match &found {
            ModelInfoOf::Row(found) => (found.key.clone(), false),
            ModelInfoOf::Rule(found) => (found.key.clone(), true),
            ModelInfoOf::Unmapped => {
                let registered = self.deployment.params.model.as_str();
                return names_the_deployment(model, registered).then(|| {
                    (
                        Map::from_iter([("key".to_owned(), json!(registered))]),
                        false,
                    )
                });
            }
        };
        let fields = reads.fields_of(&found)?;
        Some((
            fields
                .into_iter()
                .chain([("key".to_owned(), json!(key))])
                .collect(),
            generalized,
        ))
    }
}

/// `model` names the deployment's own model, as it is written, without its provider, or behind it
fn names_the_deployment(model: &str, registered: &str) -> bool {
    model == registered
        || get_custom_llm_provider(model, None).is_some_and(|named| {
            registered == named.model
                || registered == format!("{}/{}", named.custom_llm_provider, named.model)
        })
}

impl RegistryHost for RustModelInfoHost<'_> {
    async fn find_model_info(&self, lookup: &ModelInfoLookup) -> Result<Value, Error> {
        Ok(match lookup {
            ModelInfoLookup::ModelInfo {
                model,
                tolerate,
                exact,
            } => {
                let model = model.as_str().unwrap_or_default();
                match (self.row(model), tolerate, exact) {
                    (Some((row, generalized)), _, true) => {
                        json!({"row": row, "generalized": generalized})
                    }
                    (Some((row, _)), _, false) => Value::Object(row),
                    (None, true, _) => json!({"failed": true}),
                    (None, false, _) => return Err(unmapped_model_error(model)),
                }
            }
            ModelInfoLookup::CostEntry { key, .. } => match self.catalog.lookup(key) {
                Some(found) if found.matched_key == key => json!({"entry": found.entry.fields()}),
                _ => Value::Null,
            },
            ModelInfoLookup::Provider { model } => {
                let declared = self.deployment.params.custom_llm_provider.as_deref();
                let resolved = get_custom_llm_provider(model, declared)
                    .ok_or_else(|| unmapped_model_error(model))?;
                json!([resolved.model, resolved.custom_llm_provider])
            }
            ModelInfoLookup::UserModelInfo => Value::Object(self.deployment.model_info.raw.clone()),
            ModelInfoLookup::PatternModels { .. }
            | ModelInfoLookup::Discovered { .. }
            | ModelInfoLookup::GroupParams { .. }
            | ModelInfoLookup::GroupDeployment { .. }
            | ModelInfoLookup::GroupCapabilities { .. }
            | ModelInfoLookup::GroupSeed { .. }
            | ModelInfoLookup::ReasoningIntersect { .. } => Value::Null,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use litellm_router_core::registry::DeploymentFilter;
    use rstest::rstest;

    use super::*;

    fn catalog() -> Catalog {
        let row =
            || json!({"litellm_provider": "anthropic", "mode": "chat", "max_input_tokens": 1});
        let rows = json!({
            "claude-test-9": {"aliases": ["claude-test-9-latest"], "litellm_provider": "anthropic", "mode": "chat"},
            "claude-dated-9": row(),
        });
        Catalog::parse(&serde_json::to_vec(&rows).unwrap())
            .unwrap()
            .value
    }

    fn deployment(model: &str) -> Arc<Deployment> {
        let config = litellm_config::Config::from_yaml(&format!(
            "model_list:\n  - model_name: served\n    litellm_params:\n      model: {model}\n      api_key: provider-key\n"
        ))
        .unwrap();
        crate::boot::router_without_host(&config)
            .registry()
            .deployments(&DeploymentFilter::default())
            .remove(0)
    }

    /// The key is the one the catalog lookup matched: an alias as written, and a dated snapshot by the undated row
    /// its stripped name finds. A model the catalog does not map answers only for the deployment's own model
    #[rstest]
    #[case::an_alias("anthropic/claude-test-9-latest", Some("claude-test-9-latest"))]
    #[case::a_dated_snapshot("anthropic/claude-dated-9-2099-01-01", Some("claude-dated-9"))]
    #[case::the_deployments_own_unmapped_model("anthropic/no-such-9", Some("anthropic/no-such-9"))]
    #[case::another_unmapped_model("anthropic/other-9", None)]
    fn a_model_is_read_under_the_key_the_catalog_lookup_matched(
        #[case] model: &str,
        #[case] key: Option<&str>,
    ) {
        let catalog = catalog();
        let deployment = deployment("anthropic/no-such-9");
        let host = RustModelInfoHost {
            catalog: &catalog,
            deployment: &deployment,
        };

        let row = host.row(model);

        assert_eq!(
            row.as_ref()
                .and_then(|(row, _)| row.get("key"))
                .and_then(Value::as_str),
            key
        );
    }

    /// The deployment's own model is named as written, or behind the provider its model leaves out
    #[rstest]
    #[case::as_written("anthropic/no-such-9", "anthropic/no-such-9", true)]
    #[case::behind_its_provider("anthropic/no-such-9", "no-such-9", true)]
    #[case::without_the_provider_it_was_registered_with("no-such-9", "anthropic/no-such-9", false)]
    #[case::another_model("anthropic/other-9", "anthropic/no-such-9", false)]
    fn the_deployments_own_model_is_named_as_python_tries_it(
        #[case] model: &str,
        #[case] registered: &str,
        #[case] named: bool,
    ) {
        assert_eq!(names_the_deployment(model, registered), named);
    }
}
