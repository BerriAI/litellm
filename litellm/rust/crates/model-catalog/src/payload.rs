//! The `model_info` a router writes under a deployment's id (`deployment_model_cost_payload` and
//! `cost_map_backend_model` in `litellm/router_rust/surface/registry.py`): the deployment's own `model_info`, the
//! prices its `litellm_params` set, then what it inherits from the model it is priced as. A host writes the payload
//! under the deployment's id, and placement takes the shared rows from it

use indexmap::IndexMap;
use serde_json::Value;

use crate::{CatalogSource, HostValue};

/// `CustomPricingLiteLLMParams.model_fields`, in Python's order, the `litellm_params` a deployment sets its own prices
/// in. `tests/unit/test_router_model_cost_isolation.py` fails when Python's schema drifts from it
pub const CUSTOM_PRICING_FIELDS: [&str; 164] = [
    "input_cost_per_token",
    "output_cost_per_token",
    "input_cost_per_character",
    "output_cost_per_character",
    "cache_read_input_token_cost",
    "explicit_cache_read_input_token_cost",
    "cache_creation_input_token_cost",
    "cache_creation_input_token_cost_above_1hr",
    "cache_creation_input_token_cost_above_12hr",
    "cache_creation_input_token_cost_above_12hr_flex",
    "cache_creation_input_token_cost_above_12hr_priority",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority",
    "cache_creation_input_token_cost_above_12hr_batches",
    "cache_creation_input_token_cost_above_12hr_ultrafast",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast",
    "tiered_pricing",
    "cost_per_second",
    "input_cost_per_second",
    "input_cost_per_text_message",
    "output_cost_per_second",
    "output_cost_per_second_1080p",
    "output_cost_per_video_clip",
    "output_cost_per_second_480p",
    "output_cost_per_second_720p",
    "output_cost_per_second_768p",
    "output_cost_per_second_2k",
    "output_cost_per_second_4k",
    "output_cost_per_image_512",
    "output_cost_per_image_1024",
    "output_cost_per_image_1536",
    "output_cost_per_image_1K",
    "output_cost_per_image_2K",
    "output_cost_per_billable_unit",
    "input_cost_per_pixel",
    "output_cost_per_pixel",
    "input_cost_per_token_flex",
    "input_cost_per_token_priority",
    "input_cost_per_token_balanced",
    "input_cost_per_token_ultrafast",
    "cache_creation_input_token_cost_above_100k_tokens",
    "cache_creation_input_token_cost_above_1hr_above_100k_tokens",
    "cache_creation_input_token_cost_above_200k_tokens",
    "cache_creation_input_token_cost_above_272k_tokens",
    "cache_creation_input_token_cost_above_272k_tokens_priority",
    "cache_creation_input_token_cost_above_272k_tokens_flex",
    "cache_creation_input_token_cost_above_272k_tokens_ultrafast",
    "cache_creation_input_token_cost_flex",
    "cache_creation_input_token_cost_priority",
    "cache_creation_input_token_cost_ultrafast",
    "cache_creation_input_audio_token_cost",
    "cache_read_input_token_cost_flex",
    "cache_read_input_token_cost_priority",
    "cache_read_input_token_cost_balanced",
    "cache_read_input_token_cost_ultrafast",
    "cache_read_input_token_cost_above_100k_tokens",
    "cache_read_input_token_cost_above_200k_tokens",
    "cache_read_input_token_cost_above_200k_tokens_priority",
    "cache_read_input_token_cost_above_272k_tokens_priority",
    "cache_read_input_token_cost_above_272k_tokens_flex",
    "cache_read_input_token_cost_above_272k_tokens_ultrafast",
    "cache_read_input_token_cost_batches",
    "cache_read_input_token_cost_above_100k_tokens_batches",
    "cache_read_input_token_cost_above_200k_tokens_batches",
    "cache_read_input_token_cost_above_272k_tokens_batches",
    "cache_read_input_audio_token_cost_batches",
    "cache_read_input_image_token_cost_batches",
    "cache_creation_input_token_cost_batches",
    "cache_creation_input_token_cost_above_100k_tokens_batches",
    "cache_creation_input_token_cost_above_200k_tokens_batches",
    "cache_creation_input_token_cost_above_272k_tokens_batches",
    "cache_read_input_audio_token_cost",
    "cache_read_input_audio_token_cost_flex",
    "cache_read_input_audio_token_cost_priority",
    "cache_read_input_image_token_cost",
    "cache_read_input_image_token_cost_priority",
    "input_cost_per_character_above_128k_tokens",
    "input_cost_per_audio_token",
    "input_cost_per_audio_token_flex",
    "input_cost_per_audio_token_above_200k_tokens",
    "input_cost_per_audio_token_above_200k_tokens_flex",
    "input_cost_per_audio_token_above_200k_tokens_priority",
    "input_cost_per_audio_token_above_200k_tokens_batches",
    "input_cost_per_audio_token_priority",
    "input_cost_per_token_cache_hit",
    "input_cost_per_token_above_128k_tokens",
    "input_cost_per_token_above_100k_tokens",
    "input_cost_per_token_above_200k_tokens",
    "input_cost_per_token_above_200k_tokens_priority",
    "input_cost_per_token_above_272k_tokens_priority",
    "input_cost_per_token_above_272k_tokens_flex",
    "input_cost_per_token_above_272k_tokens_ultrafast",
    "input_cost_per_token_above_200k_tokens_batches",
    "input_cost_per_token_above_200k_tokens_flex",
    "input_cost_per_token_above_100k_tokens_batches",
    "input_cost_per_token_above_272k_tokens_batches",
    "input_cost_per_query",
    "input_cost_per_image",
    "input_cost_per_image_above_128k_tokens",
    "input_cost_per_audio_per_second",
    "input_cost_per_audio_per_second_above_128k_tokens",
    "input_cost_per_video_per_second",
    "input_cost_per_video_per_second_above_128k_tokens",
    "input_cost_per_video_per_second_above_15s_interval",
    "input_cost_per_video_per_second_above_8s_interval",
    "input_cost_per_audio_token_batches",
    "input_cost_per_image_token_batches",
    "input_cost_per_token_batches",
    "input_cost_per_video_token_batches",
    "output_cost_per_token_batches",
    "output_cost_per_token_flex",
    "output_cost_per_token_priority",
    "output_cost_per_token_balanced",
    "output_cost_per_token_ultrafast",
    "output_cost_per_audio_token",
    "output_cost_per_token_above_128k_tokens",
    "output_cost_per_token_above_100k_tokens",
    "output_cost_per_token_above_200k_tokens",
    "output_cost_per_token_above_200k_tokens_priority",
    "output_cost_per_token_above_272k_tokens_priority",
    "output_cost_per_token_above_272k_tokens_flex",
    "output_cost_per_token_above_272k_tokens_ultrafast",
    "output_cost_per_token_above_200k_tokens_batches",
    "output_cost_per_token_above_200k_tokens_flex",
    "output_cost_per_token_above_100k_tokens_batches",
    "output_cost_per_token_above_272k_tokens_batches",
    "output_cost_per_character_above_128k_tokens",
    "output_cost_per_image",
    "output_cost_per_image_token",
    "output_cost_per_image_token_batches",
    "output_cost_per_image_token_priority",
    "output_cost_per_image_token_flex",
    "output_cost_per_video_token",
    "output_cost_per_reasoning_token",
    "output_cost_per_reasoning_token_flex",
    "output_cost_per_reasoning_token_priority",
    "output_cost_per_video",
    "output_cost_per_video_per_second",
    "output_cost_per_audio_per_second",
    "search_context_cost_per_query",
    "search_queries_cost_per_query",
    "google_maps_grounding_cost_per_query",
    "citation_cost_per_token",
    "cache_read_input_token_cost_above_272k_tokens",
    "cache_read_input_token_cost_above_512k_tokens",
    "input_cost_per_image_token",
    "input_cost_per_image_token_priority",
    "input_cost_per_video_token",
    "input_cost_per_token_above_272k_tokens",
    "input_cost_per_token_above_512k_tokens",
    "output_cost_per_token_above_272k_tokens",
    "output_cost_per_token_above_512k_tokens",
    "output_vector_size",
    "ocr_cost_per_page",
    "ocr_cost_per_page_batches",
    "ocr_cost_per_credit",
    "annotation_cost_per_page",
    "annotation_cost_per_page_batches",
    "regional_processing_uplift_multiplier_eu",
    "regional_processing_uplift_multiplier_us",
    "fedramp_uplift_multiplier",
    "regional_endpoint_uplift_multiplier",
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
/// `SERVICE_TIER_COST_KEY_SUFFIXES`
const SERVICE_TIER_SUFFIXES: [&str; 4] = ["_balanced", "_flex", "_priority", "_ultrafast"];
/// A rate any of which keeps an off-peak entry from copying its backend's base rates
const OFF_PEAK_BASE_RATE_FIELDS: [&str; 4] = [
    "input_cost_per_token",
    "input_cost_per_second",
    "cost_per_second",
    "tiered_pricing",
];
const INPUT_RATE: &str = "input_cost_per_token";
const OUTPUT_RATE: &str = "output_cost_per_token";
const BEDROCK: &str = "bedrock";
const BEDROCK_PREFIX: &str = "bedrock/";

/// A host value the payload also reads as a list
pub trait PayloadValue: HostValue {
    /// The value read as `list`, `None` when it is not one
    fn as_list(&self) -> Option<Vec<Self>>;
}

impl PayloadValue for Value {
    fn as_list(&self) -> Option<Vec<Self>> {
        self.as_array().cloned()
    }
}

/// `get_model_info` for one model: the key it found and the `ModelInfo` fields it answered with, and whether a
/// capability rule rather than a row answered
#[derive(Clone, Debug, PartialEq)]
pub struct BackendInfo<V> {
    pub key: String,
    pub fields: IndexMap<String, V>,
    pub generalized: bool,
}

/// What the payload reads besides the deployment
pub trait PayloadSource<V>: CatalogSource<V> {
    /// `get_model_info(model, custom_llm_provider=provider)`, `None` when it raises
    fn backend_model_info(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> Result<Option<BackendInfo<V>>, Self::Error>;
    /// `unpriced_bedrock_arn(model)`: a Bedrock ARN the cost map does not price
    fn unpriced_bedrock_arn(&self, model: &str) -> Result<bool, Self::Error>;
    /// `contains_bedrock_arn(model)`
    fn contains_bedrock_arn(&self, model: &str) -> Result<bool, Self::Error>;
    /// `cost_map_key_declared_prices(key)`
    fn declared_prices(&self, key: &str) -> Result<IndexMap<String, V>, Self::Error>;
    /// `bedrock_profile_pricing(profile_key, overrides)`
    fn profile_pricing(
        &self,
        profile_key: &str,
        overrides: &IndexMap<String, V>,
    ) -> Result<IndexMap<String, V>, Self::Error>;
    /// `ptu_terms(model_info) is not None and is_ptu_cost_attribution_enabled()`
    fn attributes_ptu_cost(&self, model_info: &IndexMap<String, V>) -> Result<bool, Self::Error>;
    /// `base_fields_replaced_by(value)`: the base fields a write of `value` supersedes without naming them
    fn fields_replaced_by(&self, value: &IndexMap<String, V>) -> Result<Vec<String>, Self::Error>;
}

/// The `model_info` the router writes under the id of the deployment `model_info` and `litellm_params` describe,
/// each as its pydantic model dumps it without `None`s
pub fn deployment_payload<V: PayloadValue, S: PayloadSource<V>>(
    model_info: &IndexMap<String, V>,
    litellm_params: &IndexMap<String, V>,
    source: &S,
) -> Result<IndexMap<String, V>, S::Error> {
    let model = text(litellm_params, "model").unwrap_or_default();
    let backend = backend_model(model_info, litellm_params, source)?;
    let provider = text(model_info, "pricing_provider")
        .or_else(|| text(litellm_params, "custom_llm_provider"));
    let provider = provider.as_deref();
    let custom = CUSTOM_PRICING_FIELDS
        .iter()
        .filter_map(|field| Some(((*field).to_owned(), set(litellm_params, field)?.clone())));
    let priced: IndexMap<String, V> = model_info.clone().into_iter().chain(custom).collect();
    let profile_backend = set(litellm_params, "model_id").is_some_and(HostValue::truthy)
        && backend != model
        && bedrock_profile(litellm_params, &model);
    let with_profile = match profile_backend {
        true => merged(priced.clone(), profile_pricing(&backend, &priced, source)?),
        false => priced,
    };
    let rates_model = match profile_backend && source.contains_bedrock_arn(&backend)? {
        true => model.clone(),
        false => backend,
    };
    let inherit = Inherit {
        source,
        model: &rates_model,
        provider,
    };
    let off_peak = merged(
        with_profile.clone(),
        inherit.off_peak_base_rates(&with_profile)?,
    );
    let cached = match set(&off_peak, INPUT_RATE) {
        Some(_) => merged(off_peak.clone(), inherit.cache_pricing(&off_peak)?),
        None => off_peak,
    };
    let tiers = merged(cached.clone(), inherit.service_tier_pricing(&cached)?);
    let tiered_output = merged(tiers.clone(), inherit.tiered_output_rate(&tiers)?);
    let clips = inherit.clip_rates(&tiered_output, set(litellm_params, "aws_region_name"))?;
    Ok(merged(tiered_output, clips))
}

/// The model a deployment's prices are inherited from (`cost_map_backend_model`): its priced `base_model`, else an
/// invoked Bedrock profile the cost map prices, else its own model
pub fn backend_model<V: PayloadValue, S: PayloadSource<V>>(
    model_info: &IndexMap<String, V>,
    litellm_params: &IndexMap<String, V>,
    source: &S,
) -> Result<String, S::Error> {
    for section in [model_info, litellm_params] {
        if let Some(base_model) = text(section, "base_model").filter(|base| !base.is_empty())
            && !source.unpriced_bedrock_arn(&base_model)?
        {
            return Ok(base_model);
        }
    }
    let model = text(litellm_params, "model").unwrap_or_default();
    let Some(invoked) = text(litellm_params, "model_id").filter(|invoked| !invoked.is_empty())
    else {
        return Ok(model);
    };
    if !bedrock_profile(litellm_params, &model) {
        return Ok(model);
    }
    let profile_model = match invoked.starts_with(BEDROCK_PREFIX) {
        true => invoked.clone(),
        false => format!("{BEDROCK_PREFIX}{invoked}"),
    };
    let profile = registration_info(
        source,
        invoked.strip_prefix(BEDROCK_PREFIX).unwrap_or(&invoked),
    )?;
    match profile {
        Some(profile) if !source.declared_prices(&profile.key)?.is_empty() => Ok(profile_model),
        _ => Ok(model),
    }
}

/// `_bedrock_profile`
fn bedrock_profile<V: HostValue>(litellm_params: &IndexMap<String, V>, model: &str) -> bool {
    text(litellm_params, "custom_llm_provider").as_deref() == Some(BEDROCK)
        || model.starts_with(BEDROCK_PREFIX)
}

/// `lookup_model_info_for_registration(model, "bedrock")`, which misses where a capability rule answered
fn registration_info<V, S: PayloadSource<V>>(
    source: &S,
    model: &str,
) -> Result<Option<BackendInfo<V>>, S::Error> {
    Ok(source
        .backend_model_info(model, Some(BEDROCK))?
        .filter(|info| !info.generalized))
}

/// `_bedrock_profile_pricing`
fn profile_pricing<V, S: PayloadSource<V>>(
    backend: &str,
    priced: &IndexMap<String, V>,
    source: &S,
) -> Result<IndexMap<String, V>, S::Error> {
    match registration_info(
        source,
        backend.strip_prefix(BEDROCK_PREFIX).unwrap_or(backend),
    )? {
        Some(profile) => source.profile_pricing(&profile.key, priced),
        None => Ok(IndexMap::new()),
    }
}

/// The rates a deployment inherits from `model` under `provider`
struct Inherit<'a, S> {
    source: &'a S,
    model: &'a str,
    provider: Option<&'a str>,
}

impl<S> Inherit<'_, S> {
    /// `_backend_model_info`
    fn info<V>(&self) -> Result<Option<IndexMap<String, V>>, S::Error>
    where
        S: PayloadSource<V>,
    {
        Ok(self
            .source
            .backend_model_info(self.model, self.provider)?
            .map(|info| info.fields))
    }

    /// `_backend_cost_entry`: the cost map row under the key `get_model_info` found
    fn entry<V>(&self) -> Result<Option<IndexMap<String, V>>, S::Error>
    where
        S: PayloadSource<V>,
    {
        match self.source.backend_model_info(self.model, self.provider)? {
            Some(info) => self.source.row(&info.key),
            None => Ok(None),
        }
    }

    /// `_inherited_cache_pricing`
    fn cache_pricing<V: PayloadValue>(
        &self,
        priced: &IndexMap<String, V>,
    ) -> Result<IndexMap<String, V>, S::Error>
    where
        S: PayloadSource<V>,
    {
        let explicit = set(priced, "cache_read_input_token_cost")
            .is_none()
            .then_some(EXPLICIT_CACHE_READ);
        let missing: Vec<&str> = CACHE_PRICING_FIELDS
            .into_iter()
            .chain(explicit)
            .filter(|field| set(priced, field).is_none())
            .collect();
        if missing.is_empty() {
            return Ok(IndexMap::new());
        }
        Ok(self
            .info()?
            .map(|info| taken(&info, missing))
            .unwrap_or_default())
    }

    /// `_inherited_service_tier_pricing`
    fn service_tier_pricing<V: PayloadValue>(
        &self,
        priced: &IndexMap<String, V>,
    ) -> Result<IndexMap<String, V>, S::Error>
    where
        S: PayloadSource<V>,
    {
        if self.source.attributes_ptu_cost(priced)? {
            return Ok(IndexMap::new());
        }
        if set(priced, INPUT_RATE).is_none() && set(priced, OUTPUT_RATE).is_none() {
            return Ok(IndexMap::new());
        }
        let Some(entry) = self.entry()? else {
            return Ok(IndexMap::new());
        };
        let tier_fields: Vec<&str> = entry
            .keys()
            .map(String::as_str)
            .filter(|field| {
                SERVICE_TIER_SUFFIXES
                    .iter()
                    .any(|suffix| field.ends_with(suffix))
            })
            .filter(|field| set(priced, field).is_none())
            .collect();
        Ok(taken(&entry, tier_fields))
    }

    /// `_inherited_off_peak_base_rates`: the whole backend row, for an entry whose off-peak rates name no base rate
    fn off_peak_base_rates<V: PayloadValue>(
        &self,
        priced: &IndexMap<String, V>,
    ) -> Result<IndexMap<String, V>, S::Error>
    where
        S: PayloadSource<V>,
    {
        if !set(priced, "off_peak_pricing").is_some_and(HostValue::truthy) {
            return Ok(IndexMap::new());
        }
        if OFF_PEAK_BASE_RATE_FIELDS
            .iter()
            .any(|field| set(priced, field).is_some())
        {
            return Ok(IndexMap::new());
        }
        let Some(entry) = self.entry()? else {
            return Ok(IndexMap::new());
        };
        let superseded = self.source.fields_replaced_by(priced)?;
        let copied: Vec<&str> = entry
            .keys()
            .map(String::as_str)
            .filter(|field| {
                set(priced, field).is_none() && !superseded.iter().any(|replaced| replaced == field)
            })
            .collect();
        Ok(taken(&entry, copied))
    }

    /// `_inherited_tiered_output_rate`: the flat output rate a tier table without one inherits
    fn tiered_output_rate<V: PayloadValue>(
        &self,
        priced: &IndexMap<String, V>,
    ) -> Result<IndexMap<String, V>, S::Error>
    where
        S: PayloadSource<V>,
    {
        let Some(tiers) = set(priced, "tiered_pricing").and_then(PayloadValue::as_list) else {
            return Ok(IndexMap::new());
        };
        let each_tier_prices_output = tiers.iter().all(|tier| {
            tier.as_map()
                .is_some_and(|tier| tier.contains_key(OUTPUT_RATE))
        });
        if tiers.is_empty() || set(priced, OUTPUT_RATE).is_some() || each_tier_prices_output {
            return Ok(IndexMap::new());
        }
        let rate = self
            .info()?
            .and_then(|info| info.get(OUTPUT_RATE).filter(|rate| rate.truthy()).cloned());
        Ok(rate
            .map(|rate| IndexMap::from([(OUTPUT_RATE.to_owned(), rate)]))
            .unwrap_or_default())
    }

    /// `_inherited_clip_rates`: per-second audio and video input rates for a token-priced entry, from the cost map row
    /// of the region it is sent to when there is one, else from its model's
    fn clip_rates<V: PayloadValue>(
        &self,
        priced: &IndexMap<String, V>,
        region: Option<&V>,
    ) -> Result<IndexMap<String, V>, S::Error>
    where
        S: PayloadSource<V>,
    {
        if !set(priced, INPUT_RATE).is_some_and(HostValue::truthy) {
            return Ok(IndexMap::new());
        }
        let missing: Vec<&str> = CLIP_RATE_FIELDS
            .into_iter()
            .filter(|field| set(priced, field).is_none())
            .collect();
        if missing.is_empty() {
            return Ok(IndexMap::new());
        }
        let region = match region {
            Some(region) => self.source.text_of(region)?,
            None => "None".to_owned(),
        };
        let regional_key = match self.provider {
            Some(provider) => {
                let unprefixed = self
                    .model
                    .strip_prefix(&format!("{provider}/"))
                    .unwrap_or(self.model);
                format!("{provider}/{region}/{unprefixed}")
            }
            None => {
                let (prefix, unprefixed) = self.model.split_once('/').unwrap_or((self.model, ""));
                format!("{prefix}/{region}/{unprefixed}")
            }
        };
        let rates = match self.source.row(&regional_key)? {
            Some(regional) => Some(regional),
            None => self.info()?,
        };
        Ok(rates
            .map(|rates| taken(&rates, missing))
            .unwrap_or_default())
    }
}

/// `fields[name]` unless it is missing or `None`, as `fields.get(name) is not None` reads it
fn set<'a, V: HostValue>(fields: &'a IndexMap<String, V>, name: &str) -> Option<&'a V> {
    fields.get(name).filter(|value| !value.is_none())
}

fn text<V: HostValue>(fields: &IndexMap<String, V>, name: &str) -> Option<String> {
    set(fields, name).and_then(V::text)
}

/// `fields` of `from` that `from` sets
fn taken<'a, V: HostValue>(
    from: &IndexMap<String, V>,
    fields: impl IntoIterator<Item = &'a str>,
) -> IndexMap<String, V> {
    fields
        .into_iter()
        .filter_map(|field| Some((field.to_owned(), set(from, field)?.clone())))
        .collect()
}

/// `{**base, **added}`
fn merged<V>(base: IndexMap<String, V>, added: IndexMap<String, V>) -> IndexMap<String, V> {
    base.into_iter().chain(added).collect()
}

#[cfg(test)]
mod tests {
    //! Parity with Python's payload. `fixtures/deployment_payload_parity.json` was captured once from Python's
    //! `deployment_model_cost_payload`, each deployment's dumped `model_info` and `litellm_params` beside the payload
    //! it returned over the fixture's cost map. The source answers each Python helper over that cost map the way the
    //! helper reads it, so a case fails only when the rule here departs from Python's

    use std::convert::Infallible;

    use rstest::rstest;
    use serde::Deserialize;
    use serde_json::{Map, json};

    use super::*;
    use crate::{InferredProvider, Refusal};

    const FIXTURE: &str = include_str!("../fixtures/deployment_payload_parity.json");

    #[derive(Deserialize)]
    struct Fixture {
        cost_map: IndexMap<String, IndexMap<String, Value>>,
        deployments: IndexMap<String, Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        model_info: IndexMap<String, Value>,
        litellm_params: IndexMap<String, Value>,
        payload: IndexMap<String, Value>,
    }

    struct Table {
        rows: IndexMap<String, IndexMap<String, Value>>,
        ptu_attributed: bool,
    }

    fn is_price(field: &str) -> bool {
        field.contains("cost")
    }

    impl CatalogSource<Value> for Table {
        type Error = Infallible;

        fn refused(&self, refusal: Refusal) -> Infallible {
            unreachable!("no fixture deployment is refused: {refusal}")
        }

        fn find_key(&self, name: &str) -> Result<Option<String>, Infallible> {
            Ok(self.rows.contains_key(name).then(|| name.to_owned()))
        }

        fn row(&self, key: &str) -> Result<Option<IndexMap<String, Value>>, Infallible> {
            Ok(self.rows.get(key).cloned())
        }

        fn capability_fields(
            &self,
            _: &str,
        ) -> Result<Option<IndexMap<String, Value>>, Infallible> {
            Ok(None)
        }

        fn filling_fields(&self, _: &str, _: &str) -> Result<IndexMap<String, Value>, Infallible> {
            Ok(IndexMap::new())
        }

        fn is_provider(&self, name: &str) -> Result<bool, Infallible> {
            Ok(matches!(name, "anthropic" | "bedrock"))
        }

        fn provider_cost_key(&self, _: &str, _: &str) -> Result<Option<String>, Infallible> {
            Ok(None)
        }

        fn inferred_provider(&self, _: &str) -> Result<Option<InferredProvider>, Infallible> {
            Ok(None)
        }

        fn renamed_model(&self, _: &str, _: Option<&str>) -> Result<Option<String>, Infallible> {
            Ok(None)
        }

        fn text_of(&self, value: &Value) -> Result<String, Infallible> {
            Ok(value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_owned))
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

        fn new_map(&self, fields: IndexMap<String, Value>) -> Value {
            Value::Object(fields.into_iter().collect())
        }

        fn new_list(&self, items: Vec<Value>) -> Value {
            Value::Array(items)
        }

        fn new_none(&self) -> Value {
            Value::Null
        }
    }

    impl PayloadSource<Value> for Table {
        /// The row under the model itself, else under the model without its provider prefix
        fn backend_model_info(
            &self,
            model: &str,
            provider: Option<&str>,
        ) -> Result<Option<BackendInfo<Value>>, Infallible> {
            let unprefixed = provider
                .and_then(|provider| model.strip_prefix(&format!("{provider}/")))
                .or_else(|| model.split_once('/').map(|(_, rest)| rest));
            Ok([Some(model), unprefixed]
                .into_iter()
                .flatten()
                .find_map(|key| {
                    Some(BackendInfo {
                        key: key.to_owned(),
                        fields: self.rows.get(key)?.clone(),
                        generalized: false,
                    })
                }))
        }

        fn unpriced_bedrock_arn(&self, model: &str) -> Result<bool, Infallible> {
            Ok(model.contains("arn:aws:bedrock") && !self.rows.contains_key(model))
        }

        fn contains_bedrock_arn(&self, model: &str) -> Result<bool, Infallible> {
            Ok(model.contains("arn:aws:bedrock"))
        }

        fn declared_prices(&self, key: &str) -> Result<IndexMap<String, Value>, Infallible> {
            Ok(self
                .rows
                .get(key)
                .map(|row| {
                    taken(
                        row,
                        row.keys()
                            .map(String::as_str)
                            .filter(|field| is_price(field)),
                    )
                })
                .unwrap_or_default())
        }

        /// `pricing_with_overrides`: the profile's prices with the deployment's own on top
        fn profile_pricing(
            &self,
            profile_key: &str,
            overrides: &IndexMap<String, Value>,
        ) -> Result<IndexMap<String, Value>, Infallible> {
            let own = taken(
                overrides,
                overrides
                    .keys()
                    .map(String::as_str)
                    .filter(|field| is_price(field)),
            );
            Ok(merged(self.declared_prices(profile_key)?, own))
        }

        fn attributes_ptu_cost(&self, _: &IndexMap<String, Value>) -> Result<bool, Infallible> {
            Ok(self.ptu_attributed)
        }

        fn fields_replaced_by(
            &self,
            value: &IndexMap<String, Value>,
        ) -> Result<Vec<String>, Infallible> {
            Ok((set(value, "cache_read_input_token_cost").is_some()
                && set(value, EXPLICIT_CACHE_READ).is_none())
            .then(|| EXPLICIT_CACHE_READ.to_owned())
            .into_iter()
            .collect())
        }
    }

    fn fixture() -> Fixture {
        serde_json::from_str(FIXTURE).unwrap()
    }

    fn table(fixture: &Fixture, ptu_attributed: bool) -> Table {
        Table {
            rows: fixture.cost_map.clone(),
            ptu_attributed,
        }
    }

    /// Python's ints and floats compare equal, so a rate dumped as `0.0` and read back as `0` is the same rate
    fn numbers_as_floats(fields: IndexMap<String, Value>) -> Map<String, Value> {
        fn float(value: Value) -> Value {
            match value {
                Value::Number(number) => json!(number.as_f64().unwrap()),
                Value::Array(items) => Value::Array(items.into_iter().map(float).collect()),
                Value::Object(fields) => Value::Object(
                    fields
                        .into_iter()
                        .map(|(key, value)| (key, float(value)))
                        .collect(),
                ),
                other => other,
            }
        }
        fields
            .into_iter()
            .map(|(key, value)| (key, float(value)))
            .collect()
    }

    #[rstest]
    #[case::own_rates_in_model_info("own-rates-in-model-info")]
    #[case::own_rates_in_params("own-rates-in-params")]
    #[case::base_model_in_model_info("base-model-in-model-info")]
    #[case::base_model_in_params("base-model-in-params")]
    #[case::own_cache_read_rate("own-cache-read-rate")]
    #[case::only_an_output_rate("only-an-output-rate")]
    #[case::tiers_without_an_output_rate("tiers-without-an-output-rate")]
    #[case::tiers_each_pricing_output("tiers-each-pricing-output")]
    #[case::an_unlisted_model("an-unlisted-model")]
    #[case::a_free_input_rate("a-free-input-rate")]
    #[case::off_peak_rates_only("off-peak-rates-only")]
    #[case::a_region_with_its_own_row("a-region-with-its-own-row")]
    #[case::an_invoked_bedrock_profile("an-invoked-bedrock-profile")]
    #[case::no_prices_of_its_own("no-prices-of-its-own")]
    fn the_payload_is_the_one_python_writes(#[case] name: &str) {
        let fixture = fixture();
        let case = &fixture.deployments[name];

        let Ok(payload) = deployment_payload(
            &case.model_info,
            &case.litellm_params,
            &table(&fixture, false),
        );

        assert_eq!(
            numbers_as_floats(payload),
            numbers_as_floats(case.payload.clone())
        );
    }

    /// With PTU cost attribution on, a reserved deployment's own rates keep their tier rates to themselves
    #[rstest]
    fn a_ptu_attributed_deployment_inherits_no_tier_rates() {
        let fixture = fixture();
        let case = &fixture.deployments["own-rates-in-model-info"];

        let Ok(payload) = deployment_payload(
            &case.model_info,
            &case.litellm_params,
            &table(&fixture, true),
        );

        assert_eq!(
            (
                payload.get("input_cost_per_token_priority"),
                payload.get("cache_read_input_token_cost")
            ),
            (None, case.payload.get("cache_read_input_token_cost"))
        );
    }
}
