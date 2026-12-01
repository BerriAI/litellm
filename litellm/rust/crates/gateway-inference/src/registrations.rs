//! Every deployment registered into the cost map by model-catalog's `register_deployment`, the sequence Python's
//! router registers it by, with each `register_model` write landed and merged by model-catalog's rules into this
//! host's own table.
//!
//! The rules are the ones Python runs. What this host answers itself is where it reads only the cost map, so these
//! answers are approximations of Python's, each named where it is answered:
//! - a provider is a name `LlmProviders` parses or one the cost map lists rows under
//! - `get_llm_provider` for a model named without one is its provider prefix
//! - no provider has a cost key of its own, and no Azure or Vertex name is read as another model
//! - a Bedrock ARN is any `arn:` name, priced only when the cost map lists it
//! - a deployment never accrues PTU flat cost, since `admit` sends a PTU deployment to Python

use std::collections::{BTreeSet, HashSet};
use std::str::FromStr;
use std::sync::Arc;

use indexmap::IndexMap;
use litellm_core_utils::get_llm_provider_logic::{LlmProviders, get_custom_llm_provider};
use litellm_model_catalog::{
    BackendInfo, CUSTOM_PRICING_FIELDS, Catalog, CatalogSource, CatalogView, CostMap, Current,
    DeploymentFields, DeploymentTable, InferredProvider, ModelInfoOf, PayloadSource,
    PlacementSource, Refusal, WriteSource, model_info_of, register_deployment, registration_base,
    registration_write, without_overridden_price_variants,
};
use litellm_router_core::Deployment;
use serde_json::{Value, json};

use crate::registered::{RegisteredRow, Registrations};

type Fields = IndexMap<String, Value>;

/// Registers every deployment as Python's router does
pub struct DeploymentRegistrations;

impl Registrations for DeploymentRegistrations {
    fn rows(&self, cost_map: &CostMap, deployments: &[Arc<Deployment>]) -> Vec<RegisteredRow> {
        let table = deployments
            .iter()
            .fold(Table::new(cost_map), |table, deployment| {
                table.registered(deployment)
            });
        table
            .rows
            .into_iter()
            .map(|(key, row)| RegisteredRow {
                key,
                fields: row.fields.into_iter().collect(),
                written: row.registered_fields,
            })
            .collect()
    }
}

/// The installed cost map with the rows registered so far on top
struct Table<'a> {
    cost_map: &'a CostMap,
    providers: HashSet<String>,
    rows: IndexMap<String, Row>,
}

#[derive(Clone)]
struct Row {
    fields: Fields,
    registered_fields: BTreeSet<String>,
}

impl<'a> Table<'a> {
    fn new(cost_map: &'a CostMap) -> Self {
        let providers = cost_map
            .catalog()
            .served()
            .filter_map(|(_, fields)| fields.get("litellm_provider")?.as_str())
            .map(str::to_owned)
            .collect();
        Self {
            cost_map,
            providers,
            rows: IndexMap::new(),
        }
    }

    fn catalog(&self) -> &Catalog {
        self.cost_map.catalog()
    }

    /// The deployment registered on top. A deployment whose registration is refused stops there, as Python's router
    /// drops it
    fn registered(mut self, deployment: &Arc<Deployment>) -> Self {
        let model_info: Fields = deployment.model_info.raw.clone().into_iter().collect();
        let litellm_params: Fields = deployment.raw_params.clone().into_iter().collect();
        let _refused = register_deployment(
            &mut self,
            DeploymentFields {
                id: Some(&deployment.id),
                model_info: &model_info,
                litellm_params: &litellm_params,
            },
        );
        self
    }

    /// One `register_model` write of `registration` under `key`: landed, merged over the row there, and written under
    /// every name that shares that row
    fn write(&mut self, key: &str, registration: &Fields, custom_llm_provider: Option<&str>) {
        let Ok(landing) = registration_base(key, registration, custom_llm_provider, &*self) else {
            return;
        };
        let current = self.current(&landing.key);
        let merged = registration_write(
            current.as_ref().map(|row| Current {
                fields: &row.fields,
                registered_fields: &row.registered_fields,
            }),
            &landing.base,
            registration,
            &*self,
        );
        let row = Row {
            fields: merged.fields,
            registered_fields: merged.registered_fields,
        };
        let names: Vec<String> = match self.cost_map.names(&landing.key) {
            [] => vec![landing.key.clone()],
            names => names.to_vec(),
        };
        self.rows
            .extend(names.into_iter().map(|name| (name, row.clone())));
    }

    /// The row a write under `key` lands over: one registered before, else the cost map's own
    fn current(&self, key: &str) -> Option<Row> {
        self.rows.get(key).cloned().or_else(|| {
            Some(Row {
                fields: self.catalog().get(key)?.clone().into_iter().collect(),
                registered_fields: BTreeSet::new(),
            })
        })
    }
}

impl CatalogSource<Value> for Table<'_> {
    type Error = Refusal;

    fn refused(&self, refusal: Refusal) -> Refusal {
        refusal
    }

    fn find_key(&self, name: &str) -> Result<Option<String>, Refusal> {
        Ok(match self.rows.contains_key(name) {
            true => Some(name.to_owned()),
            false => self.catalog().find_key(name),
        })
    }

    fn row(&self, key: &str) -> Result<Option<Fields>, Refusal> {
        Ok(self.current(key).map(|row| row.fields))
    }

    fn capability_fields(&self, name: &str) -> Result<Option<Fields>, Refusal> {
        Ok(self
            .catalog()
            .capability_rules()
            .matching(name)
            .map(|fields| fields.into_iter().collect()))
    }

    fn filling_fields(&self, key: &str, provider: &str) -> Result<Fields, Refusal> {
        Ok(self
            .catalog()
            .capability_rules()
            .filling(key, provider)
            .into_iter()
            .collect())
    }

    fn is_provider(&self, name: &str) -> Result<bool, Refusal> {
        Ok(LlmProviders::from_str(name).is_ok() || self.providers.contains(name))
    }

    fn provider_cost_key(&self, _: &str, _: &str) -> Result<Option<String>, Refusal> {
        Ok(None)
    }

    fn inferred_provider(&self, model: &str) -> Result<Option<InferredProvider>, Refusal> {
        Ok(
            get_custom_llm_provider(model, None).map(|resolved| InferredProvider {
                split_model: resolved.model.to_owned(),
                provider: resolved.custom_llm_provider.to_owned(),
            }),
        )
    }

    fn renamed_model(&self, _: &str, _: Option<&str>) -> Result<Option<String>, Refusal> {
        Ok(None)
    }

    fn text_of(&self, value: &Value) -> Result<String, Refusal> {
        Ok(value
            .as_str()
            .map_or_else(|| value.to_string(), str::to_owned))
    }

    fn new_none(&self) -> Value {
        Value::Null
    }

    fn new_text(&self, text: &str) -> Value {
        json!(text)
    }

    fn new_bool(&self, flag: bool) -> Value {
        json!(flag)
    }

    fn new_int(&self, number: i64) -> Value {
        json!(number)
    }

    fn new_map(&self, fields: Fields) -> Value {
        Value::Object(fields.into_iter().collect())
    }

    fn new_list(&self, items: Vec<Value>) -> Value {
        Value::Array(items)
    }
}

impl PayloadSource<Value> for Table<'_> {
    fn backend_model_info(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> Result<Option<BackendInfo<Value>>, Refusal> {
        Ok(match model_info_of(model, provider, self)? {
            ModelInfoOf::Row(info) => Some(BackendInfo {
                key: info.key,
                fields: info.fields,
                generalized: false,
            }),
            ModelInfoOf::Generalized(info) => Some(BackendInfo {
                key: info.key,
                fields: info.fields,
                generalized: true,
            }),
            ModelInfoOf::Unmapped => None,
        })
    }

    fn unpriced_bedrock_arn(&self, model: &str) -> Result<bool, Refusal> {
        Ok(model.contains("arn:") && self.declared_prices(model)?.is_empty())
    }

    fn contains_bedrock_arn(&self, model: &str) -> Result<bool, Refusal> {
        Ok(model.contains("arn:"))
    }

    fn declared_prices(&self, key: &str) -> Result<Fields, Refusal> {
        Ok(self
            .current(key)
            .map(|row| prices(&row.fields))
            .unwrap_or_default())
    }

    /// `bedrock_profile_pricing`: the profile's prices, the deployment's own on top
    fn profile_pricing(&self, profile_key: &str, overrides: &Fields) -> Result<Fields, Refusal> {
        let declared = self.declared_prices(profile_key)?;
        let own = prices(overrides);
        Ok(without_overridden_price_variants(declared, &own, self)
            .into_iter()
            .chain(own)
            .collect())
    }

    fn attributes_ptu_cost(&self, _: &Fields) -> Result<bool, Refusal> {
        Ok(false)
    }
}

impl DeploymentTable<Value> for Table<'_> {
    fn register_under_id(
        &mut self,
        id: &str,
        fields: Fields,
        _model: &str,
        custom_llm_provider: Option<&str>,
    ) -> Result<(), Refusal> {
        self.write(id, &fields, custom_llm_provider);
        Ok(())
    }

    fn register_shared(&mut self, rows: Vec<(String, Fields)>) -> Result<(), Refusal> {
        rows.iter()
            .for_each(|(key, fields)| self.write(key, fields, None));
        Ok(())
    }
}

impl PlacementSource<Value> for Table<'_> {
    fn catalog_field(&self, key: &str, field: &str) -> Result<Option<Option<Value>>, Refusal> {
        Ok(self
            .catalog()
            .get(key)
            .map(|row| row.get(field).filter(|value| !value.is_null()).cloned()))
    }
}

impl WriteSource<Value> for Table<'_> {
    fn new_none(&self) -> Value {
        Value::Null
    }

    fn new_int(&self, number: i64) -> Value {
        json!(number)
    }

    fn new_float(&self, number: f64) -> Value {
        json!(number)
    }

    fn new_map(&self, fields: Fields) -> Value {
        Value::Object(fields.into_iter().collect())
    }
}

/// The price fields of `fields` that are set, as `is_server_derived_pricing_key` picks them
fn prices(fields: &Fields) -> Fields {
    fields
        .iter()
        .filter(|(field, value)| {
            CUSTOM_PRICING_FIELDS.contains(&field.as_str()) && !value.is_null()
        })
        .map(|(field, value)| (field.clone(), value.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use litellm_model_catalog::IntegrityLimits;
    use rstest::rstest;
    use serde_json::Map;

    use super::*;
    use crate::test_support::deployment;

    const COST_MAP: &str = r#"{
        "claude-test-1": {"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": 1e-06, "output_cost_per_token": 5e-06,
            "cache_creation_input_token_cost": 1.25e-06, "cache_read_input_token_cost": 1e-07,
            "input_cost_per_token_priority": 2e-06, "output_cost_per_token_priority": 1e-05, "input_cost_per_audio_per_second": 0.0001},
        "claude-test-base": {"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": 3e-06, "output_cost_per_token": 1.5e-05,
            "cache_read_input_token_cost": 3e-07, "explicit_cache_read_input_token_cost": 4e-07, "cache_creation_input_token_cost_above_1hr": 6e-06, "output_cost_per_token_flex": 7e-06}
    }"#;

    fn floats(fields: Map<String, Value>) -> Map<String, Value> {
        fields
            .into_iter()
            .map(|(field, value)| match value.as_f64() {
                Some(number) => (field, json!(number)),
                None => (field, value),
            })
            .collect()
    }

    /// Rows Python's router wrote under each deployment's id over `COST_MAP`, read back from `litellm.model_cost` at
    /// `6d8c2e009e5`. Python's `ModelInfo` adds `db_model` and `member_auto_router`, which price nothing and are left
    /// out here
    #[rstest]
    #[case::own_rates_in_model_info(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"input_cost_per_token": 2e-06, "output_cost_per_token": 8e-06}),
        json!({
            "input_cost_per_token": 2e-06, "output_cost_per_token": 8e-06,
            "cache_creation_input_token_cost": 1.25e-06, "cache_read_input_token_cost": 1e-07,
            "explicit_cache_read_input_token_cost": null, "input_cost_per_token_priority": 2e-06,
            "output_cost_per_token_priority": 1e-05, "input_cost_per_audio_per_second": 0.0001
        })
    )]
    #[case::own_cache_read_rate_over_a_base_model(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"base_model": "claude-test-base", "input_cost_per_token": 2e-06, "cache_read_input_token_cost": 2e-07}),
        json!({
            "base_model": "claude-test-base", "input_cost_per_token": 2e-06, "cache_read_input_token_cost": 2e-07,
            "cache_creation_input_token_cost_above_1hr": 6e-06, "explicit_cache_read_input_token_cost": null,
            "output_cost_per_token_flex": 7e-06
        })
    )]
    #[case::a_rate_written_as_text(
        json!({"model": "anthropic/claude-test-1", "input_cost_per_token": "2e-06"}),
        json!({}),
        json!({
            "input_cost_per_token": 2e-06, "cache_creation_input_token_cost": 1.25e-06,
            "cache_read_input_token_cost": 1e-07, "explicit_cache_read_input_token_cost": null,
            "input_cost_per_token_priority": 2e-06, "output_cost_per_token_priority": 1e-05,
            "input_cost_per_audio_per_second": 0.0001
        })
    )]
    fn a_deployment_registers_the_row_python_writes_under_its_id(
        #[case] params: Value,
        #[case] model_info: Value,
        #[case] expected: Value,
    ) {
        let cost_map =
            CostMap::read(COST_MAP.as_bytes(), None, IntegrityLimits::UNCHECKED).unwrap();
        let mut params = params.as_object().cloned().unwrap();
        params.insert("api_key".to_owned(), json!("provider-key"));
        let mut model_info = model_info.as_object().cloned().unwrap();
        model_info.insert("id".to_owned(), json!("deployment-1"));
        let mut expected = expected.as_object().cloned().unwrap();
        expected.insert("id".to_owned(), json!("deployment-1"));

        let rows = DeploymentRegistrations.rows(
            &cost_map,
            &[deployment(Value::Object(params), Value::Object(model_info))],
        );

        let id_row = rows
            .into_iter()
            .find(|row| row.key == "deployment-1")
            .unwrap();
        let sorted = |fields: Map<String, Value>| {
            floats(fields)
                .into_iter()
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        assert_eq!(sorted(id_row.fields), sorted(expected));
    }

    /// A pre-routing strategy deployment's own prices stay off the row under its id, as Python's router leaves them off
    #[rstest]
    fn a_strategy_router_deployment_registers_none_of_its_own_prices() {
        let cost_map =
            CostMap::read(COST_MAP.as_bytes(), None, IntegrityLimits::UNCHECKED).unwrap();

        let rows = DeploymentRegistrations.rows(
            &cost_map,
            &[deployment(
                json!({"model": "auto_router/complexity_router", "input_cost_per_token": 2e-06}),
                json!({"id": "deployment-1", "max_input_tokens": 1000}),
            )],
        );

        let id_row = rows
            .into_iter()
            .find(|row| row.key == "deployment-1")
            .unwrap();
        assert_eq!(
            (
                id_row.fields.get("max_input_tokens"),
                id_row.fields.get("input_cost_per_token"),
            ),
            (Some(&json!(1000)), None)
        );
    }

    /// The shared row a deployment writes under its backend model carries its schema facts, never its prices, so the
    /// cost map's prices for that model stay as listed
    #[rstest]
    fn the_shared_row_keeps_the_cost_maps_prices() {
        let cost_map =
            CostMap::read(COST_MAP.as_bytes(), None, IntegrityLimits::UNCHECKED).unwrap();

        let rows = DeploymentRegistrations.rows(
            &cost_map,
            &[deployment(
                json!({"model": "anthropic/claude-test-1", "api_key": "provider-key"}),
                json!({"id": "deployment-1", "input_cost_per_token": 2e-06, "max_input_tokens": 1000}),
            )],
        );

        let shared = rows
            .into_iter()
            .find(|row| row.key == "claude-test-1")
            .unwrap();
        let listed = cost_map.catalog().get("claude-test-1").unwrap();
        let priced = |fields: &Map<String, Value>| prices(&fields.clone().into_iter().collect());
        assert_eq!(priced(&shared.fields), priced(listed));
    }
}
