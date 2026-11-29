//! The cost map row Python's router writes under a deployment's id when the deployment sets prices
//! of its own (`register_deployment_pricing` in `litellm/router_rust/surface/registry.py`), which a
//! call with custom pricing is priced from.
//!
//! The row is `deployment_model_cost_payload` written over an id no row holds, as `register_model`
//! writes it: the deployment's `model_info`, the pricing fields of its `litellm_params` on top, then
//! the cache, service tier, tiered output and clip rates it inherits from the model it is priced
//! as, its `base_model` or else its own model.
//!
//! This is the gateway's copy of that rule, and Python keeps its own. A deployment Python prices by
//! a path not ported here is [`Unported`], and its calls go to Python.

use litellm_core_utils::get_llm_provider_logic::get_custom_llm_provider;
use litellm_model_catalog::wire::{Fields, FlatKey};
use litellm_model_catalog::{Catalog, ModelInfoLookup, lookup};
use litellm_router_core::Deployment;
use serde_json::{Map, Value};

/// A deployment whose row Python builds by a path not ported here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
pub enum Unported {
    /// `model_info.off_peak_pricing`, which copies the whole backend row first
    #[strum(serialize = "model_info.off_peak_pricing")]
    OffPeakPricing,
    /// A Bedrock `model_id`, priced from its inference profile
    #[strum(serialize = "litellm_params.model_id")]
    ModelId,
    #[strum(serialize = "model_info.pricing_provider")]
    PricingProvider,
    /// PTU capacity, whose rates Python zeroes and whose tier rates it may leave out
    #[strum(serialize = "model_info.ptu_count")]
    Ptu,
    /// A Bedrock ARN as `base_model`, which Python prices only when the cost map lists it
    #[strum(serialize = "base_model arn")]
    BaseModelArn,
    /// An id the cost map or a capability rule already prices, which Python writes on top of
    #[strum(serialize = "model_info.id")]
    IdHasRow,
}

/// Pricing fields of `CustomPricingLiteLLMParams` the flat price grammar does not name.
const PRICING_BLOCKS: [&str; 11] = [
    "tiered_pricing",
    "search_context_cost_per_query",
    "output_cost_per_video_clip",
    "regional_endpoint_uplift_multiplier",
    "regional_processing_uplift_multiplier_eu",
    "regional_processing_uplift_multiplier_us",
    "fedramp_uplift_multiplier",
    "input_cost_per_token_cache_hit",
    "output_cost_per_audio_per_second",
    "output_vector_size",
    "search_queries_cost_per_query",
];

const CACHE_PRICING_FIELDS: [&str; 5] = [
    "cache_creation_input_token_cost",
    "cache_creation_input_token_cost_above_1hr",
    "cache_creation_input_token_cost_above_200k_tokens",
    "cache_read_input_token_cost",
    "cache_read_input_token_cost_above_200k_tokens",
];
const EXPLICIT_CACHE_READ: &str = "explicit_cache_read_input_token_cost";
const CLIP_RATE_FIELDS: [&str; 2] = [
    "input_cost_per_audio_per_second",
    "input_cost_per_video_per_second",
];
const SERVICE_TIER_SUFFIXES: [&str; 4] = ["_balanced", "_flex", "_priority", "_ultrafast"];

/// The row under `deployment`'s id, as Python's router writes it over `catalog`.
pub fn row(deployment: &Deployment, catalog: &Catalog) -> Result<Fields, Unported> {
    let model_info = &deployment.model_info.raw;
    let params = &deployment.raw_params;
    let backend = Backend::of(deployment, catalog)?;
    let declared = set_fields(model_info);
    let custom = set_fields(params).filter(|(field, _)| is_pricing_field(field));
    let priced: Fields = declared.chain(custom).collect();
    let cached = with_inherited(priced, |priced| backend.cache_pricing(priced));
    let tiered = with_inherited(cached, |cached| backend.service_tier_pricing(cached));
    let tier_output = with_inherited(tiered, |tiered| backend.tiered_output_rate(tiered));
    let payload = with_inherited(tier_output, |payload| {
        backend.clip_rates(payload, params.get("aws_region_name"))
    });
    Ok(written(payload))
}

/// The model a deployment's prices are inherited from, and how the cost map holds it.
struct Backend<'a> {
    catalog: &'a Catalog,
    model: String,
    provider: Option<String>,
    /// `get_model_info` for the model: its fields, and the cost map key it found them under
    info: Option<(Option<String>, Fields)>,
}

impl<'a> Backend<'a> {
    fn of(deployment: &Deployment, catalog: &'a Catalog) -> Result<Self, Unported> {
        let model_info = &deployment.model_info.raw;
        let set = |fields: &Map<String, Value>, field: &str| {
            fields.get(field).is_some_and(|value| !value.is_null())
        };
        if set(model_info, "off_peak_pricing") {
            return Err(Unported::OffPeakPricing);
        }
        if set(&deployment.raw_params, "model_id") {
            return Err(Unported::ModelId);
        }
        if set(model_info, "pricing_provider") {
            return Err(Unported::PricingProvider);
        }
        if set(model_info, "ptu_count") || set(model_info, "cost_per_ptu_per_hour") {
            return Err(Unported::Ptu);
        }
        let provider = deployment.params.custom_llm_provider.clone();
        if !matches!(
            lookup(
                catalog,
                catalog.capability_rules(),
                &deployment.id,
                provider.as_deref().unwrap_or_default()
            ),
            ModelInfoLookup::Missing
        ) {
            return Err(Unported::IdHasRow);
        }
        let model = base_model(model_info)
            .or_else(|| base_model(&deployment.raw_params))
            .unwrap_or(&deployment.params.model);
        if model.contains("arn:") {
            return Err(Unported::BaseModelArn);
        }
        Ok(Self {
            catalog,
            info: model_info_of(catalog, model, provider.as_deref()),
            model: model.to_owned(),
            provider,
        })
    }

    fn info(&self) -> Option<&Fields> {
        self.info.as_ref().map(|(_, fields)| fields)
    }

    /// The model's own cost map row, which a capability rule never is
    fn entry(&self) -> Option<&Fields> {
        let (key, _) = self.info.as_ref()?;
        self.catalog.get(key.as_deref()?)
    }

    /// `_inherited_cache_pricing`
    fn cache_pricing(&self, priced: &Fields) -> Fields {
        if !is_set(priced, "input_cost_per_token") {
            return Fields::new();
        }
        let explicit =
            (!is_set(priced, "cache_read_input_token_cost")).then_some(EXPLICIT_CACHE_READ);
        let fields = CACHE_PRICING_FIELDS.into_iter().chain(explicit);
        missing_from(self.info(), priced, fields)
    }

    /// `_inherited_service_tier_pricing`
    fn service_tier_pricing(&self, priced: &Fields) -> Fields {
        if !is_set(priced, "input_cost_per_token") && !is_set(priced, "output_cost_per_token") {
            return Fields::new();
        }
        let Some(entry) = self.entry() else {
            return Fields::new();
        };
        let tier_fields = entry.keys().map(String::as_str).filter(|field| {
            SERVICE_TIER_SUFFIXES
                .iter()
                .any(|suffix| field.ends_with(suffix))
        });
        missing_from(Some(entry), priced, tier_fields)
    }

    /// `_inherited_tiered_output_rate`
    fn tiered_output_rate(&self, priced: &Fields) -> Fields {
        let Some(Value::Array(tiers)) = priced.get("tiered_pricing") else {
            return Fields::new();
        };
        let priced_per_tier = tiers.iter().all(|tier| {
            tier.as_object()
                .is_some_and(|tier| tier.contains_key("output_cost_per_token"))
        });
        if tiers.is_empty() || is_set(priced, "output_cost_per_token") || priced_per_tier {
            return Fields::new();
        }
        self.info()
            .and_then(|info| info.get("output_cost_per_token"))
            .filter(|rate| truthy(rate))
            .map(|rate| Fields::from_iter([("output_cost_per_token".to_owned(), rate.clone())]))
            .unwrap_or_default()
    }

    /// `_inherited_clip_rates`: from the row of the region the deployment is sent to when the cost
    /// map lists one, else from the model's
    fn clip_rates(&self, priced: &Fields, region: Option<&Value>) -> Fields {
        if !priced.get("input_cost_per_token").is_some_and(truthy) {
            return Fields::new();
        }
        let region = region.map_or_else(|| "None".to_owned(), python_str);
        let regional_key = match &self.provider {
            Some(provider) => {
                let unprefixed = self
                    .model
                    .strip_prefix(&format!("{provider}/"))
                    .unwrap_or(&self.model);
                format!("{provider}/{region}/{unprefixed}")
            }
            None => {
                let (prefix, unprefixed) = self.model.split_once('/').unwrap_or((&self.model, ""));
                format!("{prefix}/{region}/{unprefixed}")
            }
        };
        let rates = self.catalog.get(&regional_key).or_else(|| self.info());
        missing_from(rates, priced, CLIP_RATE_FIELDS)
    }
}

fn base_model(fields: &Map<String, Value>) -> Option<&str> {
    fields
        .get("base_model")
        .and_then(Value::as_str)
        .filter(|base_model| !base_model.is_empty())
}

/// `get_model_info(model, custom_llm_provider=provider)`: the fields it answers with, and the cost
/// map key they came from when a row and not a capability rule answered. `None` where it raises. A
/// model named without its provider takes the provider of its cost map row, as `get_llm_provider`
/// finds it.
fn model_info_of(
    catalog: &Catalog,
    model: &str,
    provider: Option<&str>,
) -> Option<(Option<String>, Fields)> {
    let provider = get_custom_llm_provider(model, provider)
        .map(|resolved| resolved.custom_llm_provider.to_owned())
        .or_else(|| {
            let listed = catalog.lookup(model)?;
            Some(listed.entry.field("litellm_provider")?.as_str()?.to_owned())
        })?;
    match lookup(catalog, catalog.capability_rules(), model, &provider) {
        ModelInfoLookup::Row(key) => Some((Some(key.clone()), catalog.get(&key)?.clone())),
        ModelInfoLookup::Rule(fields) => Some((None, fields)),
        ModelInfoLookup::Missing => None,
    }
}

fn is_pricing_field(field: &str) -> bool {
    FlatKey::parse(field).is_some() || PRICING_BLOCKS.contains(&field)
}

fn is_set(fields: &Fields, field: &str) -> bool {
    fields.get(field).is_some_and(|value| !value.is_null())
}

fn set_fields(fields: &Map<String, Value>) -> impl Iterator<Item = (String, Value)> + '_ {
    fields
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(field, value)| (field.clone(), value.clone()))
}

/// `fields` of `from` that are set there and not in `priced`
fn missing_from<'a>(
    from: Option<&Fields>,
    priced: &Fields,
    fields: impl IntoIterator<Item = &'a str>,
) -> Fields {
    let Some(from) = from else {
        return Fields::new();
    };
    fields
        .into_iter()
        .filter(|field| !is_set(priced, field))
        .filter_map(|field| {
            Some((
                field.to_owned(),
                from.get(field).filter(|value| !value.is_null())?.clone(),
            ))
        })
        .collect()
}

fn with_inherited(priced: Fields, inherited: impl FnOnce(&Fields) -> Fields) -> Fields {
    let added = inherited(&priced);
    priced.into_iter().chain(added).collect()
}

/// What `register_model` writes for `payload` over an id no row holds: its set fields, a number
/// written as text read as a number (`update_dictionary`), and the base fields it supersedes
/// without naming them cleared (`base_fields_replaced_by`).
fn written(payload: Fields) -> Fields {
    let replaced_cache_read = (is_set(&payload, "cache_read_input_token_cost")
        && !is_set(&payload, EXPLICIT_CACHE_READ))
    .then_some(EXPLICIT_CACHE_READ);
    let replaced_video_price = (!is_set(&payload, "output_cost_per_video")
        && (is_set(&payload, "output_cost_per_second")
            || is_set(&payload, "output_cost_per_video_per_second")))
    .then_some("output_cost_per_video");
    let cleared = [replaced_cache_read, replaced_video_price]
        .into_iter()
        .flatten()
        .map(|field| (field.to_owned(), Value::Null));
    payload
        .into_iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(field, value)| (field, number_from_text(value)))
        .chain(cleared)
        .collect()
}

/// `_convert_stringified_numbers`
fn number_from_text(value: Value) -> Value {
    let Value::String(text) = &value else {
        return value;
    };
    let parsed = match text.contains(['e', 'E', '.']) {
        true => text
            .parse::<f64>()
            .ok()
            .and_then(|number| serde_json::Number::from_f64(number).map(Value::Number)),
        false => text.parse::<i64>().ok().map(Value::from),
    };
    parsed.unwrap_or(value)
}

fn truthy(value: &Value) -> bool {
    litellm_python_compat::truthy::json_truthy(value)
}

/// How Python's f-string spells a region read from params
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support::deployment;

    /// Rows Python's router wrote under each deployment's id over this cost map, read back from
    /// `litellm.model_cost` on 2026-11-29. Python's `ModelInfo` adds its own defaults
    /// (`db_model`, `member_auto_router`), which price nothing and are left out here.
    fn catalog() -> Catalog {
        Catalog::parse(
            json!({
                "claude-test-1": {
                    "litellm_provider": "anthropic", "mode": "chat",
                    "input_cost_per_token": 1e-06, "output_cost_per_token": 5e-06,
                    "cache_creation_input_token_cost": 1.25e-06, "cache_read_input_token_cost": 1e-07,
                    "input_cost_per_token_priority": 2e-06, "output_cost_per_token_priority": 1e-05,
                    "input_cost_per_audio_per_second": 0.0001
                },
                "claude-test-base": {
                    "litellm_provider": "anthropic", "mode": "chat",
                    "input_cost_per_token": 3e-06, "output_cost_per_token": 1.5e-05,
                    "cache_read_input_token_cost": 3e-07, "explicit_cache_read_input_token_cost": 4e-07,
                    "cache_creation_input_token_cost_above_1hr": 6e-06, "output_cost_per_token_flex": 7e-06
                }
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap()
        .value
    }

    fn numbers_as_floats(value: Value) -> Value {
        match value {
            Value::Number(number) => json!(number.as_f64().unwrap()),
            Value::Array(items) => Value::Array(items.into_iter().map(numbers_as_floats).collect()),
            Value::Object(fields) => Value::Object(
                fields
                    .into_iter()
                    .map(|(field, value)| (field, numbers_as_floats(value)))
                    .collect(),
            ),
            other => other,
        }
    }

    #[rstest]
    #[case::own_rates_in_model_info(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"input_cost_per_token": 2e-06, "output_cost_per_token": 8e-06}),
        json!({
            "cache_creation_input_token_cost": 1.25e-06, "cache_read_input_token_cost": 1e-07,
            "explicit_cache_read_input_token_cost": null, "input_cost_per_audio_per_second": 0.0001,
            "input_cost_per_token": 2e-06, "input_cost_per_token_priority": 2e-06,
            "output_cost_per_token": 8e-06, "output_cost_per_token_priority": 1e-05
        })
    )]
    #[case::own_rates_in_params(
        json!({"model": "anthropic/claude-test-1", "input_cost_per_token": 2e-06, "output_cost_per_token": 8e-06}),
        json!({}),
        json!({
            "cache_creation_input_token_cost": 1.25e-06, "cache_read_input_token_cost": 1e-07,
            "explicit_cache_read_input_token_cost": null, "input_cost_per_audio_per_second": 0.0001,
            "input_cost_per_token": 2e-06, "input_cost_per_token_priority": 2e-06,
            "output_cost_per_token": 8e-06, "output_cost_per_token_priority": 1e-05
        })
    )]
    #[case::own_rates_over_a_base_model(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"base_model": "claude-test-base", "input_cost_per_token": 2e-06}),
        json!({
            "base_model": "claude-test-base", "cache_creation_input_token_cost_above_1hr": 6e-06,
            "cache_read_input_token_cost": 3e-07, "explicit_cache_read_input_token_cost": 4e-07,
            "input_cost_per_token": 2e-06, "output_cost_per_token_flex": 7e-06
        })
    )]
    #[case::own_cache_read_rate(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"base_model": "claude-test-base", "input_cost_per_token": 2e-06, "cache_read_input_token_cost": 2e-07}),
        json!({
            "base_model": "claude-test-base", "cache_creation_input_token_cost_above_1hr": 6e-06,
            "cache_read_input_token_cost": 2e-07, "explicit_cache_read_input_token_cost": null,
            "input_cost_per_token": 2e-06, "output_cost_per_token_flex": 7e-06
        })
    )]
    #[case::only_an_output_rate(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"output_cost_per_token": 8e-06}),
        json!({
            "input_cost_per_token_priority": 2e-06, "output_cost_per_token": 8e-06,
            "output_cost_per_token_priority": 1e-05
        })
    )]
    #[case::tiers_without_an_output_rate(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"tiered_pricing": [{"range": [0, 1000], "input_cost_per_token": 2e-06}]}),
        json!({
            "output_cost_per_token": 5e-06,
            "tiered_pricing": [{"range": [0, 1000], "input_cost_per_token": 2e-06}]
        })
    )]
    #[case::a_rate_written_as_text(
        json!({"model": "anthropic/claude-test-1", "input_cost_per_token": "2e-06"}),
        json!({}),
        json!({
            "cache_creation_input_token_cost": 1.25e-06, "cache_read_input_token_cost": 1e-07,
            "explicit_cache_read_input_token_cost": null, "input_cost_per_audio_per_second": 0.0001,
            "input_cost_per_token": 2e-06, "input_cost_per_token_priority": 2e-06,
            "output_cost_per_token_priority": 1e-05
        })
    )]
    #[case::an_unlisted_model(
        json!({"model": "anthropic/claude-unlisted-9"}),
        json!({"input_cost_per_token": 2e-06}),
        json!({"input_cost_per_token": 2e-06})
    )]
    #[case::a_free_input_rate(
        json!({"model": "anthropic/claude-test-1"}),
        json!({"input_cost_per_token": 0}),
        json!({
            "cache_creation_input_token_cost": 1.25e-06, "cache_read_input_token_cost": 1e-07,
            "explicit_cache_read_input_token_cost": null, "input_cost_per_token": 0.0,
            "input_cost_per_token_priority": 2e-06, "output_cost_per_token_priority": 1e-05
        })
    )]
    fn the_row_is_the_one_python_writes_under_the_deployment_id(
        #[case] params: Value,
        #[case] model_info: Value,
        #[case] expected: Value,
    ) {
        let mut params = params.as_object().cloned().unwrap();
        params.insert("api_key".to_owned(), json!("provider-key"));
        let mut model_info = model_info.as_object().cloned().unwrap();
        model_info.insert("id".to_owned(), json!("deployment-1"));
        let expected = expected
            .as_object()
            .cloned()
            .unwrap()
            .into_iter()
            .chain([("id".to_owned(), json!("deployment-1"))])
            .collect::<Map<_, _>>();

        let row = row(
            &deployment(Value::Object(params), Value::Object(model_info)),
            &catalog(),
        )
        .unwrap();

        assert_eq!(
            numbers_as_floats(Value::Object(row)),
            numbers_as_floats(Value::Object(expected))
        );
    }

    #[rstest]
    #[case::off_peak_pricing(json!({}), json!({"off_peak_pricing": {"hours_utc": [0, 6]}}), Unported::OffPeakPricing)]
    #[case::an_invoked_bedrock_model_id(json!({"model_id": "arn:aws:bedrock:model"}), json!({}), Unported::ModelId)]
    #[case::a_pricing_provider(json!({}), json!({"pricing_provider": "anthropic"}), Unported::PricingProvider)]
    #[case::ptu_capacity(json!({}), json!({"ptu_count": 2}), Unported::Ptu)]
    #[case::a_bedrock_arn_as_base_model(json!({}), json!({"base_model": "arn:aws:bedrock:us-east-1::foundation-model/x"}), Unported::BaseModelArn)]
    #[case::an_id_the_cost_map_prices(json!({}), json!({"id": "claude-test-base"}), Unported::IdHasRow)]
    fn a_row_python_builds_another_way_is_unported(
        #[case] params: Value,
        #[case] model_info: Value,
        #[case] expected: Unported,
    ) {
        let mut params = params.as_object().cloned().unwrap();
        params.insert("model".to_owned(), json!("anthropic/claude-test-1"));
        let mut model_info = model_info.as_object().cloned().unwrap();
        model_info.entry("id").or_insert(json!("deployment-1"));
        model_info.insert("input_cost_per_token".to_owned(), json!(2e-06));

        let row = row(
            &deployment(Value::Object(params), Value::Object(model_info)),
            &catalog(),
        );

        assert_eq!(row, Err(expected));
    }
}
