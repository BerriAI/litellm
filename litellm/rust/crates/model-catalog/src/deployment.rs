//! A deployment registered into a host's table as Python's router registers it (`register_deployment_pricing` in
//! `litellm/router_rust/surface/registry.py`): its payload under its id, then the shared backend rows placement picks,
//! each as one `register_model` write the host makes

use indexmap::IndexMap;

use crate::{
    CUSTOM_PRICING_FIELDS, PayloadSource, PayloadValue, PlacementSource, deployment_payload,
    shared_registrations,
};

/// The model prefix of a pre-routing strategy deployment (`classify_strategy_router_model`). Its own prices are left
/// off the rows it registers
const STRATEGY_ROUTER_PREFIX: &str = "auto_router/";

/// A deployment as the router registers it: its id, and its `model_info` and `litellm_params` each dumped without
/// `None`s
pub struct DeploymentFields<'a, V> {
    pub id: Option<&'a str>,
    pub model_info: &'a IndexMap<String, V>,
    pub litellm_params: &'a IndexMap<String, V>,
}

/// A host table a deployment registers into. Each method is one `register_model(persist_across_reloads=False)` call
pub trait DeploymentTable<V>: PayloadSource<V> + PlacementSource<V> {
    /// The row under the deployment's id, landed only on a row of `custom_llm_provider`. `model` names the deployment
    /// in the missing cache price warning, and the id joins no provider's model set
    fn register_under_id(
        &mut self,
        id: &str,
        fields: IndexMap<String, V>,
        model: &str,
        custom_llm_provider: Option<&str>,
    ) -> Result<(), Self::Error>;

    /// The shared backend rows, in order
    fn register_shared(
        &mut self,
        rows: Vec<(String, IndexMap<String, V>)>,
    ) -> Result<(), Self::Error>;
}

/// Registers `deployment` into `table`
pub fn register_deployment<V: PayloadValue, T: DeploymentTable<V>>(
    table: &mut T,
    deployment: DeploymentFields<'_, V>,
) -> Result<(), T::Error> {
    let text = |fields: &IndexMap<String, V>, name: &str| fields.get(name).and_then(V::text);
    let payload = deployment_payload(deployment.model_info, deployment.litellm_params, table)?;
    let model = text(deployment.litellm_params, "model").unwrap_or_default();
    let custom_llm_provider = text(deployment.litellm_params, "custom_llm_provider");
    let registered: IndexMap<String, V> = match model.starts_with(STRATEGY_ROUTER_PREFIX) {
        true => payload
            .into_iter()
            .filter(|(field, _)| !CUSTOM_PRICING_FIELDS.contains(&field.as_str()))
            .collect(),
        false => payload,
    };
    if let Some(id) = deployment.id {
        let provider = text(deployment.model_info, "pricing_provider")
            .filter(|provider| !provider.is_empty())
            .or_else(|| custom_llm_provider.clone());
        table.register_under_id(id, registered.clone(), &model, provider.as_deref())?;
    }
    let shared = shared_registrations(&model, custom_llm_provider.as_deref(), &registered, table)?;
    table.register_shared(shared)
}
