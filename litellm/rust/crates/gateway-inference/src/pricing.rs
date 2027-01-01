//! What the gateway prices a Messages call with: the installed cost map, read the way the Python
//! host's cost map reads it, and each deployment's pricing identity, as Python's
//! `_pricing_identity` sends it.
//!
//! How one `/v1/messages` call's cost reaches its spend log row:
//!
//! 1. Boot: `Gateway::new` hands the messages route a [`CostMapPricing`] over the
//!    gateway's cost map, so a call prices over whichever map is installed when it is priced.
//! 2. Each attempt: `MessagesAttempt::run` (`messages.rs`) sets the call's
//!    `MessagesSettings.pricing` to [`priced_as`], or `None` to leave it unpriced.
//! 3. The route (`inference-messages` `handler.rs`, `execute` and `execution_facts`) settles a
//!    `Cost`: the provider's own figure, a cache hit, a message body it prices now through
//!    `Pricing::price` (this module's `price_call` over the cost map), or a `StreamMeter` for a
//!    stream. Anything it cannot price stays `Deferred`.
//! 4. `Recorder::result_ready` (`record/attempt.rs`) keeps that cost in the attempt's
//!    `AttemptRecord`, and only the served attempt's record reaches the call's record.
//! 5. A stream's meter settles when the stream ends after its final `message_delta`
//!    (`inference-messages` `pricing.rs`, `metered_stream`). The meter is shared, so the cost
//!    already in the attempt's record sees the price.
//! 6. The spend log callback reads `Field::Cost`, which `cost` in the gateway's
//!    `callbacks/fields.rs` turns into `response_cost`: the receipt total, the settled meter's
//!    total, the provider's amount, 0 for a cache hit, and nothing for `Deferred` or a meter that
//!    never settled.
//!
//! The route's side is described in full in `inference-messages/AGENTS.md` (Pricing) and
//! `host/AGENTS.md` (`ExecutionFacts` and `Cost`).

use std::collections::HashSet;
use std::sync::{Arc, LazyLock};

use arc_swap::{ArcSwap, ArcSwapOption};
use litellm_auth::VertexParams;
use litellm_cost::adjust::CostConfig;
use litellm_cost::candidates::{CallIdentity, Named, PricingTable, TokenCall, price_token_call};
use litellm_cost::receipt::Receipt;
use litellm_inference::Error as InferenceError;
use litellm_inference_messages::{OutputCount, PricedCall, Pricing, PricingIdentity};
use litellm_llms::{bedrock_mantle::messages::transformation as mantle, vertex_ai::common_utils};
use litellm_model_catalog::wire::EntryWire;
use litellm_model_catalog::{
    Catalog, CostLookup, CostMap, KnownNames, LoweredRow, PricingContext, ScheduledCostMap,
};
use litellm_router_core::Deployment;
use litellm_secrets::source::SecretSource;
use litellm_token_counter::TokenCounter;
use serde_json::{Map, Value};

use crate::Error;
use crate::base_model_billing::{BilledUnder, billed_under};

const RENAMED_MODELS: [&str; 6] = [
    "gpt-35-turbo",
    "gpt-35-turbo-instruct",
    "azure/gpt-41",
    "azure/gpt-41-mini",
    "azure/gpt-41-nano",
    "ada",
];

/// Fields of Python's `CustomPricingLiteLLMParams` that the cost map does not read as prices.
const CUSTOM_PRICING_KEYS_OUTSIDE_PRICES: [&str; 4] = [
    "input_cost_per_token_cache_hit",
    "output_cost_per_audio_per_second",
    "output_vector_size",
    "search_queries_cost_per_query",
];

/// Prices a call over the cost map installed when it is priced, with the config's discounts and no
/// margin.
pub(crate) struct CostMapPricing {
    cost_map: Arc<ArcSwap<CostMap>>,
    config: Arc<CostConfig>,
    /// The cost map last priced over and how it is read, read again once another is installed or a scheduled price is
    /// due.
    read: ArcSwapOption<Read>,
}

struct Read {
    cost_map: ScheduledCostMap,
    context: PricingContext,
}

impl CostMapPricing {
    pub(crate) fn new(cost_map: Arc<ArcSwap<CostMap>>, config: CostConfig) -> Self {
        Self {
            cost_map,
            config: Arc::new(config),
            read: ArcSwapOption::empty(),
        }
    }

    fn read(&self, now: jiff::Timestamp) -> Arc<Read> {
        let cost_map = self.cost_map.load_full();
        if let Some(read) = self.read.load_full()
            && read.cost_map.is_current(&cost_map, now)
        {
            return read;
        }
        let read = Arc::new(Read {
            context: context(cost_map.catalog(), self.config.clone()),
            cost_map: ScheduledCostMap::at(cost_map, now),
        });
        self.read.store(Some(read.clone()));
        read
    }

    fn price_at(&self, call: &PricedCall, now: jiff::Timestamp) -> Option<Receipt> {
        let read = self.read(now);
        let lookup = CostLookup::new(&read.cost_map, &read.context);
        let token_call = call.token_call(now);
        let named = match token_call.named {
            Named::Call(identity) => Named::Call(billed_as_its_base_model(identity, &lookup)?),
            named @ Named::Model { .. } => named,
        };
        price_token_call(
            &lookup,
            TokenCall {
                named,
                ..token_call
            },
            None::<fn(&str) -> LoweredRow>,
        )
    }
}

/// The model `deployment` names the prices of, its `model_info`'s before its params'.
pub fn base_model(deployment: &Deployment) -> Option<&str> {
    [
        deployment.model_info.raw.get("base_model"),
        deployment.params.extra.get("base_model"),
    ]
    .into_iter()
    .filter_map(|named| named?.as_str())
    .find(|name| !name.is_empty())
}

/// How `catalog` is read: its own providers are the names a model path may start with.
fn context(catalog: &Catalog, config: Arc<CostConfig>) -> PricingContext {
    let providers = catalog
        .served_entries()
        .filter_map(|(_, fields)| fields.get("litellm_provider")?.as_str())
        .map(str::to_owned)
        .collect();
    PricingContext {
        rules: catalog.capability_rules().clone(),
        names: KnownNames {
            providers,
            renamed_models: RENAMED_MODELS
                .into_iter()
                .map(str::to_owned)
                .collect::<HashSet<_>>(),
        },
        config,
    }
}

impl Pricing for CostMapPricing {
    fn price(&self, call: &PricedCall) -> Option<Receipt> {
        self.price_at(call, jiff::Timestamp::now())
    }

    fn output_count(&self) -> Option<&dyn OutputCount> {
        Some(self)
    }
}

/// `identity` with the provider its `base_model` is billed under, or `None` for one left to Python.
/// Only the walk's identity changes provider, so a discount stays on the provider the call was sent
/// to.
fn billed_as_its_base_model(
    identity: CallIdentity,
    table: &impl PricingTable,
) -> Option<CallIdentity> {
    let Some(named) = identity.base_model.as_deref() else {
        return Some(identity);
    };
    match billed_under(table, &identity.provider, named) {
        BilledUnder::CallsProvider => Some(identity),
        BilledUnder::RowsProvider(provider) => Some(CallIdentity {
            provider: <&str>::from(provider).to_owned(),
            ..identity
        }),
        BilledUnder::Python => None,
    }
}

/// Python's bundled Hugging Face tokenizer for Anthropic models, `litellm_core_utils/tokenizers`.
static ANTHROPIC_TOKENIZER: LazyLock<Option<TokenCounter>> = LazyLock::new(|| {
    TokenCounter::from_json_fast(include_str!(
        "../../../../litellm_core_utils/tokenizers/anthropic_tokenizer.json"
    ))
    .inspect_err(|error| tracing::error!(%error, "the Anthropic tokenizer did not load"))
    .ok()
});

/// Python's default encoding, `get_default_encoding`.
static DEFAULT_TOKENIZER: LazyLock<Option<TokenCounter>> = LazyLock::new(|| {
    TokenCounter::from_tiktoken("cl100k_base")
        .inspect_err(|error| tracing::error!(%error, "the cl100k_base tokenizer did not load"))
        .ok()
});

/// Counts as Python's `token_counter` counts response text: with the Anthropic tokenizer for a model
/// the cost map lists under the `anthropic` provider (`uses_anthropic_tokenizer`), and with
/// `cl100k_base` for any other.
impl OutputCount for CostMapPricing {
    fn count(&self, model: &str, text: &str) -> Option<u64> {
        let cost_map = self.cost_map.load();
        let anthropic = cost_map
            .catalog()
            .get(model)
            .and_then(|fields| fields.get("litellm_provider"))
            .and_then(Value::as_str)
            == Some("anthropic");
        let tokenizer = match anthropic {
            true => &ANTHROPIC_TOKENIZER,
            false => &DEFAULT_TOKENIZER,
        };
        let counted = tokenizer.as_ref()?.count_text(text);
        counted.ok().and_then(|tokens| u64::try_from(tokens).ok())
    }
}

/// What a call to `deployment` is priced with, its region read from `secrets` as the route reads
/// it. See [`identity`].
pub(crate) async fn priced_as(
    deployment: &Deployment,
    catalog: &Catalog,
    secrets: &dyn SecretSource,
) -> Result<Option<PricingIdentity>, Error> {
    let names: &[&str] = match regional(deployment) {
        Some(Regional::Vertex) => VertexParams::LOCATION.env,
        Some(Regional::Mantle) => &mantle::COST_REGION_SECRET_NAMES,
        None => &[],
    };
    let secrets = match names.is_empty() {
        true => None,
        false => Some(secrets.resolve(names).await.map_err(InferenceError::from)?),
    };
    Ok(identity(deployment, catalog, &|name| {
        secrets.as_ref()?.get(name)
    }))
}

/// A region no cost map row names, standing in for whatever region a deployment's secrets name.
const REGION_WITHOUT_A_ROW: &str = "region-without-a-row";

/// Whether the route prices a call to `deployment` over `catalog` in whatever region it is sent to.
/// Its region is read from its params as the route reads it, but not from its secrets, so the call
/// is priced both in the region it takes when its secrets name none and in a region with no row of
/// its own, which is where any region its secrets could name and the cost map does not list prices.
pub(crate) fn priced_wherever_served(
    pricing: &dyn Pricing,
    deployment: &Deployment,
    catalog: &Catalog,
    request: &Map<String, Value>,
) -> bool {
    [None, Some(REGION_WITHOUT_A_ROW)]
        .into_iter()
        .all(|secret| {
            identity(deployment, catalog, &|_| secret.map(str::to_owned)).is_some_and(|identity| {
                litellm_inference_messages::has_price(
                    pricing,
                    &deployment.params.model,
                    deployment.params.custom_llm_provider.as_deref(),
                    identity,
                    request,
                )
            })
        })
}

/// A deployment whose price reads where it is served.
enum Regional {
    Vertex,
    Mantle,
}

fn regional(deployment: &Deployment) -> Option<Regional> {
    match deployment.provider() {
        provider if provider.starts_with("vertex_ai") => Some(Regional::Vertex),
        "bedrock_mantle" => Some(Regional::Mantle),
        "bedrock" => deployment
            .params
            .model
            .trim_start_matches("bedrock/")
            .starts_with("mantle/")
            .then_some(Regional::Mantle),
        _ => None,
    }
}

/// Whether `fields`, read by the cost map as `wire`, set a price of their own the way Python's
/// `_CUSTOM_PRICING_KEYS` finds one. `off_peak_pricing` counts only in `model_info`, so the caller
/// checks it.
fn sets_prices(fields: &Map<String, Value>, wire: &EntryWire) -> bool {
    wire.prices
        .iter()
        .any(|price| !price.flat.is_latency_optimized())
        || wire.tier_rows.is_some()
        || wire.search_context.is_some()
        || wire.output_cost_per_video_clip.is_some()
        || wire.regional_endpoint_uplift.is_some()
        || wire.residency_uplift_eu.is_some()
        || wire.residency_uplift_us.is_some()
        || wire.fedramp_uplift.is_some()
        || wire.completion_window_discount_2h.is_some()
        || wire.completion_window_discount_8h.is_some()
        || CUSTOM_PRICING_KEYS_OUTSIDE_PRICES
            .iter()
            .any(|key| fields.get(*key).is_some_and(|value| !value.is_null()))
}

/// What a call to `deployment` is priced with. `None`, so the call goes unpriced, for one Python
/// prices another way: custom pricing in its params or `model_info`, a `pricing_provider`, or a
/// Bedrock `model_id`. A Vertex AI deployment prices in the location the call is sent to, and a
/// Bedrock Mantle one in its Mantle region, as Python's `resolve_vertex_location_for_cost` and
/// `_resolve_mantle_region_for_cost` resolve them, with `env_lookup` as the environment.
pub(crate) fn identity(
    deployment: &Deployment,
    catalog: &Catalog,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<PricingIdentity> {
    let params = &deployment.params;
    let model_info = &deployment.model_info.raw;
    let set = |value: Option<&Value>| value.is_some_and(|value| !value.is_null());
    let model_info_prices = EntryWire::read(model_info);
    let custom = sets_prices(
        &deployment.raw_params,
        &EntryWire::read(&deployment.raw_params),
    ) || sets_prices(model_info, &model_info_prices)
        || model_info_prices.off_peak.is_some();
    if custom || set(params.extra.get("model_id")) || set(model_info.get("pricing_provider")) {
        return None;
    }
    let regional = regional(deployment);
    let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_owned);
    Some(PricingIdentity {
        deployment_id: Some(deployment.id.clone()),
        base_model: base_model(deployment).map(str::to_owned),
        region: match regional {
            Some(Regional::Mantle) => {
                mantle::cost_region(deployment.provider(), &params.model, params, env_lookup)
            }
            _ => None,
        },
        vertex_location: match regional {
            Some(Regional::Vertex) => Some(common_utils::cost_location(
                &params.vertex,
                &params.model,
                catalog,
                env_lookup,
            )),
            _ => None,
        },
        data_residency: text(params.extra.get("data_residency")),
    })
}

#[cfg(test)]
mod tests {
    use litellm_cost::adjust::Discounts;
    use litellm_cost::query::{Modalities, TokenUsage, WebSearchUse};
    use litellm_model_catalog::IntegrityLimits;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support::deployment;

    fn call(model: &str) -> PricedCall {
        PricedCall {
            provider: "anthropic".to_owned(),
            request_model: model.to_owned(),
            response_model: Some(model.to_owned()),
            identity: PricingIdentity {
                deployment_id: Some("deployment-1".to_owned()),
                ..PricingIdentity::default()
            },
            usage: TokenUsage {
                prompt_tokens: 1000,
                input: Modalities {
                    text: 1000,
                    ..Modalities::default()
                },
                output: Modalities {
                    text: 100,
                    ..Modalities::default()
                },
                ..TokenUsage::default()
            },
            service_tier: None,
        }
    }

    const TEXT: &str = "The quick brown fox jumps over the lazy dog. \u{dc}n\u{ef}c\u{f8}d\u{e9} and code: `fn main() { println!(\"hi\"); }` with numbers 1234567890 and JSON {\"a\": [1, 2, 3]}.";
    const TOOL_CALL: &str = r#"{"function":{"arguments":"{\"location\": \"Paris\"","name":"get_weather"},"id":"toolu_01","type":"function"}"#;

    /// The counts are Python's `litellm.token_counter(model=model, text=text,
    /// count_response_tokens=True)` in Python at commit 11142e93c16, run once over the same texts. A model
    /// the cost map lists under another provider, or none, counts on `cl100k_base`.
    #[rstest]
    #[case::text_on_an_anthropic_model("claude-opus-4-6", TEXT.to_owned(), 51)]
    #[case::text_on_a_bedrock_model("us.anthropic.claude-opus-4-6-v1", TEXT.to_owned(), 52)]
    #[case::text_on_no_model("", TEXT.to_owned(), 52)]
    #[case::a_tool_call_on_an_anthropic_model("claude-opus-4-6", format!("{TEXT}{TOOL_CALL}"), 81)]
    #[case::a_tool_call_on_no_model("", format!("{TEXT}{TOOL_CALL}"), 80)]
    fn interrupted_output_is_counted_as_python_counts_it(
        #[case] model: &str,
        #[case] text: String,
        #[case] tokens: u64,
    ) {
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(CostMap::from_bundled())),
            CostConfig::default(),
        );

        assert_eq!(
            pricing.output_count().unwrap().count(model, &text),
            Some(tokens)
        );
    }

    #[rstest]
    #[case::a_later_change_keeps_what_it_does_not_name(
        json!([
            {"effective_at": "2027-02-01T00:00:00Z", "source": "https://prices.test", "input_cost_per_token": 4e-6},
            {"effective_at": "2027-01-01T00:00:00Z", "input_cost_per_token": 2e-6, "output_cost_per_token": 1e-5,
                "input_cost_per_token_above_500_tokens": null},
        ]),
        &[
            ("2026-12-31T23:59:59Z", 0.0035),
            ("2027-01-01T00:00:00Z", 0.003),
            ("2027-01-31T23:59:59Z", 0.003),
            ("2027-02-01T00:00:00Z", 0.005),
        ]
    )]
    #[case::null_removes_a_price(
        json!([{"effective_at": "2027-01-01T00:00:00Z", "input_cost_per_token_above_500_tokens": null}]),
        &[("2026-12-31T23:59:59Z", 0.0035), ("2027-01-01T00:00:00Z", 0.0015)]
    )]
    #[case::an_offset(
        json!([{"effective_at": "2027-01-01T00:00:00-08:00", "input_cost_per_token_above_500_tokens": 2e-6}]),
        &[("2027-01-01T07:59:59Z", 0.0035), ("2027-01-01T08:00:00Z", 0.0025)]
    )]
    #[case::no_offset_is_utc(
        json!([{"effective_at": "2027-01-01T00:00:00", "input_cost_per_token_above_500_tokens": 2e-6}]),
        &[("2026-12-31T23:59:59Z", 0.0035), ("2027-01-01T00:00:00Z", 0.0025)]
    )]
    #[case::a_date_without_a_time_never_applies(
        json!([{"effective_at": "2027-01-01", "input_cost_per_token_above_500_tokens": 2e-6}]),
        &[("2026-12-31T23:59:59Z", 0.0035), ("2027-02-01T00:00:00Z", 0.0035)]
    )]
    fn a_scheduled_price_is_billed_from_its_moment_on(
        #[case] schedule: Value,
        #[case] billed: &[(&str, f64)],
    ) {
        let rows = json!({"claude-scheduled": {
            "litellm_provider": "anthropic",
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_above_500_tokens": 3e-6,
            "output_cost_per_token": 5e-6,
            "aliases": ["claude-scheduled-latest"],
            "scheduled_pricing": schedule,
        }});
        let cost_map = CostMap::read(
            rows.to_string().as_bytes(),
            None,
            IntegrityLimits::UNCHECKED,
        )
        .unwrap();
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(cost_map)),
            CostConfig::default(),
        );

        for (at, expected) in billed {
            for model in ["claude-scheduled", "claude-scheduled-latest"] {
                let receipt = pricing.price_at(&call(model), at.parse().unwrap()).unwrap();
                let total = receipt.total;
                assert!((total - expected).abs() < 1e-12, "{model} at {at}: {total}");
            }
        }
    }

    /// The bundled cost map prices a Claude call at its row's own rates.
    #[rstest]
    fn a_call_is_priced_at_its_cost_map_rows_rates() {
        let cost_map = CostMap::from_bundled();
        let row = cost_map.catalog().get("claude-opus-5-5").unwrap();
        let rate = |key: &str| row[key].as_f64().unwrap();
        let listed = 1000.0 * rate("input_cost_per_token") + 100.0 * rate("output_cost_per_token");
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(cost_map)),
            CostConfig::default(),
        );

        let receipt = pricing.price(&call("claude-opus-5-5")).unwrap();

        assert!((receipt.total - listed).abs() < 1e-12);
    }

    /// A deployment's `base_model` prices its call as Python's `completion_cost` prices it, or leaves it
    /// unpriced for Python. The call counts 1000 input and 100 output tokens, and each row's output rate
    /// is ten times its input rate.
    #[rstest]
    #[case::one_priced_by_the_calls_provider(
        "anthropic",
        "claude-served-9",
        "claude-own-9",
        Some(4.0)
    )]
    #[case::anthropics_own_row_on_bedrock(
        "bedrock",
        "anthropic.claude-served-9",
        "claude-own-9",
        Some(4.0)
    )]
    #[case::anthropics_own_row_named_with_its_provider(
        "bedrock",
        "anthropic.claude-served-9",
        "anthropic/claude-own-9",
        Some(4.0)
    )]
    #[case::vertex_ais_own_row_on_anthropic(
        "anthropic",
        "claude-served-9",
        "vertex_ai/claude-vertex-9",
        Some(10.0)
    )]
    #[case::bedrocks_own_row_on_anthropic(
        "anthropic",
        "claude-served-9",
        "anthropic.claude-served-9",
        Some(6.0)
    )]
    #[case::one_no_row_names_is_left_to_python(
        "anthropic",
        "claude-served-9",
        "claude-unlisted-9",
        None
    )]
    #[case::one_only_another_spelling_names_is_left_to_python(
        "bedrock",
        "anthropic.claude-served-9",
        "claude-vertex-9",
        None
    )]
    #[case::another_providers_row_is_left_to_python(
        "anthropic",
        "claude-served-9",
        "gemini/other-9",
        None
    )]
    #[case::a_row_listed_under_a_provider_the_route_does_not_price_is_left_to_python(
        "anthropic",
        "claude-served-9",
        "gpt-other-9",
        None
    )]
    fn a_call_is_priced_under_its_deployments_base_model(
        #[case] provider: &str,
        #[case] model: &str,
        #[case] base_model: &str,
        #[case] total: Option<f64>,
    ) {
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(rows_of_several_providers())),
            CostConfig::default(),
        );

        let receipt = pricing.price(&call_with_base_model(provider, model, base_model));

        assert_eq!(receipt.map(|receipt| rounded(receipt.total)), total);
    }

    /// A call billed under its `base_model`'s provider keeps the discount of the provider it was sent to.
    #[rstest]
    #[case::of_the_provider_the_call_was_sent_to("bedrock", 3.0)]
    #[case::of_the_base_models_provider("anthropic", 4.0)]
    fn a_discount_stays_on_the_calls_provider_under_a_base_model(
        #[case] discounted: &str,
        #[case] total: f64,
    ) {
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(rows_of_several_providers())),
            CostConfig {
                discounts: Discounts::new([(discounted.to_owned(), 0.25)]),
                ..CostConfig::default()
            },
        );

        let receipt = pricing
            .price(&call_with_base_model(
                "bedrock",
                "anthropic.claude-served-9",
                "claude-own-9",
            ))
            .unwrap();

        assert_eq!(rounded(receipt.total), total);
    }

    fn rounded(total: f64) -> f64 {
        (total * 1e9).round() / 1e9
    }

    fn call_with_base_model(provider: &str, model: &str, base_model: &str) -> PricedCall {
        PricedCall {
            provider: provider.to_owned(),
            identity: PricingIdentity {
                base_model: Some(base_model.to_owned()),
                ..call(model).identity
            },
            ..call(model)
        }
    }

    fn rows_of_several_providers() -> CostMap {
        let row = |provider: &str, input: f64| json!({"litellm_provider": provider, "mode": "chat", "input_cost_per_token": input, "output_cost_per_token": input * 10.0});
        CostMap::read(
            json!({
                "claude-served-9": row("anthropic", 0.001),
                "claude-own-9": row("anthropic", 0.002),
                "anthropic.claude-served-9": row("bedrock", 0.003),
                "gemini/other-9": row("gemini", 0.004),
                "vertex_ai/claude-vertex-9": row("vertex_ai-anthropic_models", 0.005),
                "gpt-other-9": row("openai", 0.006),
            })
            .to_string()
            .as_bytes(),
            None,
            IntegrityLimits::UNCHECKED,
        )
        .unwrap()
    }

    fn mantle_call(model: &str, region: &str, usage: TokenUsage) -> PricedCall {
        PricedCall {
            provider: "bedrock_mantle".to_owned(),
            identity: PricingIdentity {
                region: Some(region.to_owned()),
                ..call(model).identity
            },
            usage,
            ..call(model)
        }
    }

    /// A call on the `bedrock_mantle` provider is priced at the rates of the row for its model and region, with
    /// no uplift on top, as Python's `generic_cost_per_token` prices it.
    #[rstest]
    #[case::claude(
        "anthropic.claude-opus-5-5",
        "us-east-1",
        "bedrock_mantle/anthropic.claude-opus-5-5"
    )]
    #[case::claude_in_a_region_with_its_own_row(
        "anthropic.claude-opus-5-5",
        "us-gov-west-1",
        "bedrock_mantle/us-gov-west-1/anthropic.claude-opus-5-5"
    )]
    #[case::a_model_that_is_not_claude(
        "openai.gpt-oss-120b",
        "us-east-1",
        "bedrock_mantle/openai.gpt-oss-120b"
    )]
    fn a_bedrock_mantle_call_is_priced_at_its_rows_rates(
        #[case] model: &str,
        #[case] region: &str,
        #[case] row: &str,
    ) {
        let cost_map = CostMap::from_bundled();
        let row = cost_map.catalog().get(row).unwrap();
        let rate = |key: &str| row[key].as_f64().unwrap();
        let listed = 1000.0 * rate("input_cost_per_token") + 100.0 * rate("output_cost_per_token");
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(cost_map)),
            CostConfig::default(),
        );

        let receipt = pricing
            .price(&mantle_call(model, region, call(model).usage))
            .unwrap();

        assert!(
            (receipt.total - listed).abs() < 1e-12,
            "{} != {listed}",
            receipt.total
        );
    }

    /// Python bills a Mantle web search per reported call at the row's medium context price.
    #[rstest]
    #[case::the_reported_requests(2, 2.0)]
    #[case::no_fee_for_zero_reported(0, 0.0)]
    fn a_bedrock_mantle_web_search_is_billed_per_call(#[case] requests: u64, #[case] calls: f64) {
        let cost_map = CostMap::from_bundled();
        let model = "anthropic.claude-opus-5-5";
        let per_search = cost_map
            .catalog()
            .get("bedrock_mantle/anthropic.claude-opus-5-5")
            .unwrap()["search_context_cost_per_query"]["search_context_size_medium"]
            .as_f64()
            .unwrap();
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(cost_map)),
            CostConfig::default(),
        );
        let without = pricing
            .price(&mantle_call(model, "us-east-1", call(model).usage))
            .unwrap();
        let searched = TokenUsage {
            web_search: Some(WebSearchUse {
                requests,
                context: None,
            }),
            ..call(model).usage
        };

        let receipt = pricing
            .price(&mantle_call(model, "us-east-1", searched))
            .unwrap();

        assert!((receipt.total - without.total - calls * per_search).abs() < 1e-12);
    }

    /// A cost map installed after a call was priced prices the next call.
    #[rstest]
    fn a_call_is_priced_over_the_cost_map_installed_last() {
        let installed = Arc::new(ArcSwap::from_pointee(CostMap::from_bundled()));
        let pricing = CostMapPricing::new(installed.clone(), CostConfig::default());
        pricing.price(&call("claude-opus-5-5")).unwrap();
        installed.store(Arc::new(
            CostMap::read(
                br#"{"claude-opus-5-5": {"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": 0.001, "output_cost_per_token": 0.01}}"#,
                None,
                IntegrityLimits::UNCHECKED,
            )
            .unwrap(),
        ));

        let receipt = pricing.price(&call("claude-opus-5-5")).unwrap();

        assert!((receipt.total - 2.0).abs() < 1e-12);
    }

    fn identity_of(
        params: Value,
        model_info: Value,
        env: &[(&str, &str)],
    ) -> Option<PricingIdentity> {
        let catalog = Catalog::parse(
            br#"{"vertex_ai/claude-regional": {"litellm_provider": "vertex_ai-anthropic_models", "supported_regions": ["us-east5", "europe-west1"]}}"#,
        )
        .unwrap()
        .value;
        let deployment = deployment(
            params,
            json!({"id": "deployment-1"})
                .as_object()
                .cloned()
                .map(|mut info| {
                    info.extend(model_info.as_object().cloned().unwrap());
                    Value::Object(info)
                })
                .unwrap(),
        );
        identity(&deployment, &catalog, &|name| {
            env.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        })
    }

    #[rstest]
    #[case::a_cost_map_priced_deployment(json!({}), json!({}), Some(None))]
    #[case::a_base_model_in_its_params(json!({"base_model": "claude-opus-5-5"}), json!({}), Some(Some("claude-opus-5-5")))]
    #[case::a_base_model_in_its_model_info(json!({}), json!({"base_model": "claude-opus-5-5"}), Some(Some("claude-opus-5-5")))]
    #[case::a_base_model_in_both_takes_its_model_infos(json!({"base_model": "claude-haiku-5-5"}), json!({"base_model": "claude-opus-5-5"}), Some(Some("claude-opus-5-5")))]
    #[case::custom_pricing_in_its_params(json!({"input_cost_per_token": 0.000001}), json!({}), None)]
    #[case::custom_pricing_in_its_model_info(json!({}), json!({"output_cost_per_token": 0.000002}), None)]
    #[case::off_peak_pricing_in_its_model_info(json!({}), json!({"off_peak_pricing": {}}), None)]
    #[case::off_peak_pricing_in_its_params(json!({"off_peak_pricing": {}}), json!({}), Some(None))]
    #[case::a_flex_image_output_rate(json!({"output_cost_per_image_token_flex": 0.000001}), json!({}), None)]
    #[case::a_band_and_tier_combination(json!({}), json!({"input_cost_per_token_above_512k_tokens_priority": 0.000001}), None)]
    #[case::tiered_pricing(json!({"tiered_pricing": [{"range": [0, 1000], "input_cost_per_token": 0.000001}]}), json!({}), None)]
    #[case::an_uplift_multiplier(json!({}), json!({"fedramp_uplift_multiplier": 1.2}), None)]
    #[case::a_completion_window_discount(json!({}), json!({"background_completion_window_discount_multiplier_2h": 0.7}), None)]
    #[case::a_cache_hit_rate(json!({"input_cost_per_token_cache_hit": 0.000001}), json!({}), None)]
    #[case::latency_optimized_prices_alone(json!({}), json!({"input_cost_per_token_latency_optimized": 0.000001, "output_cost_per_token_latency_optimized": 0.000004}), Some(None))]
    #[case::a_latency_optimized_price_beside_a_standard_one(json!({"input_cost_per_token_latency_optimized": 0.000001}), json!({"input_cost_per_token": 0.0000008}), None)]
    #[case::a_rate_the_cost_map_has_no_meter_for(json!({}), json!({"search_queries_cost_per_query": 0.01}), None)]
    #[case::a_custom_pricing_key_left_unset(json!({"input_cost_per_token": null}), json!({}), Some(None))]
    #[case::a_pricing_provider(json!({}), json!({"pricing_provider": "anthropic"}), None)]
    #[case::an_invoked_bedrock_model_id(json!({"model_id": "arn:aws:bedrock:model"}), json!({}), None)]
    fn a_deployment_is_priced_unless_python_prices_it_another_way(
        #[case] params: Value,
        #[case] model_info: Value,
        #[case] expected: Option<Option<&str>>,
    ) {
        let mut params = params.as_object().cloned().unwrap();
        params.insert("model".to_owned(), json!("anthropic/claude-opus-5-5"));

        let identity = identity_of(Value::Object(params), model_info, &[]);

        assert_eq!(
            identity.as_ref().map(|identity| (
                identity.deployment_id.as_deref(),
                identity.base_model.as_deref()
            )),
            expected.map(|base_model| (Some("deployment-1"), base_model))
        );
    }

    #[rstest]
    #[case::the_calls_provider("anthropic", 0.25)]
    #[case::another_provider("vertex_ai", 0.0)]
    fn a_configured_discount_comes_off_the_price(#[case] discounted: &str, #[case] fraction: f64) {
        let cost_map = CostMap::from_bundled();
        let rate = |price: &str| {
            cost_map.catalog().get("claude-opus-5-5").unwrap()[price]
                .as_f64()
                .unwrap()
        };
        let listed = 1000.0 * rate("input_cost_per_token") + 100.0 * rate("output_cost_per_token");
        let pricing = CostMapPricing::new(
            Arc::new(ArcSwap::from_pointee(cost_map)),
            CostConfig {
                discounts: Discounts::new([(discounted.to_owned(), 0.25)]),
                ..CostConfig::default()
            },
        );

        let receipt = pricing.price(&call("claude-opus-5-5")).unwrap();

        assert!((receipt.total - listed * (1.0 - fraction)).abs() < 1e-12);
    }

    #[rstest]
    #[case::the_models_first_region_unconfigured(json!({"model": "vertex_ai/claude-regional"}), &[], "us-east5")]
    #[case::a_configured_region_the_model_serves(json!({"model": "vertex_ai/claude-regional", "vertex_location": "europe-west1"}), &[], "europe-west1")]
    #[case::the_other_spelling(json!({"model": "vertex_ai/claude-regional", "vertex_ai_location": "europe-west1"}), &[], "europe-west1")]
    #[case::a_configured_region_the_model_does_not_serve(json!({"model": "vertex_ai/claude-regional", "vertex_location": "asia-east1"}), &[], "us-east5")]
    #[case::the_environments_region(json!({"model": "vertex_ai/claude-regional"}), &[("VERTEX_LOCATION", "europe-west1")], "europe-west1")]
    #[case::a_model_with_no_regions_listed(json!({"model": "vertex_ai/claude-opus-5-5", "vertex_location": "asia-east1"}), &[], "asia-east1")]
    #[case::a_model_with_no_regions_unconfigured(json!({"model": "vertex_ai/claude-opus-5-5"}), &[], "us-central1")]
    fn a_vertex_ai_deployment_is_priced_in_the_location_it_is_sent_to(
        #[case] params: Value,
        #[case] env: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let identity = identity_of(params, json!({}), env).unwrap();

        assert_eq!(
            (identity.vertex_location.as_deref(), identity.region),
            (Some(expected), None)
        );
    }

    #[rstest]
    #[case::its_configured_region(json!({"model": "bedrock_mantle/claude-opus-5-5", "aws_region_name": "eu-west-1"}), &[("BEDROCK_MANTLE_REGION", "us-west-2")], "eu-west-1")]
    #[case::its_mantle_hosts_region(json!({"model": "bedrock_mantle/claude-opus-5-5", "api_base": "https://bedrock-mantle.ap-northeast-1.api.aws/v1"}), &[("BEDROCK_MANTLE_REGION", "us-west-2")], "ap-northeast-1")]
    #[case::the_environments_mantle_host(json!({"model": "bedrock_mantle/claude-opus-5-5"}), &[("BEDROCK_MANTLE_API_BASE", "https://bedrock-mantle.eu-central-1.api.aws"), ("AWS_REGION", "us-west-2")], "eu-central-1")]
    #[case::a_private_host_reads_the_environment(json!({"model": "bedrock_mantle/claude-opus-5-5", "api_base": "https://mantle.internal.test/v1"}), &[("AWS_REGION_NAME", "us-west-2")], "us-west-2")]
    #[case::the_mantle_default(json!({"model": "bedrock_mantle/claude-opus-5-5"}), &[], "us-east-1")]
    #[case::mantle_through_bedrock_configured(json!({"model": "bedrock/mantle/claude-opus-5-5", "aws_region_name": "eu-west-1"}), &[], "eu-west-1")]
    #[case::mantle_through_bedrock_from_the_environment(json!({"model": "bedrock/mantle/claude-opus-5-5"}), &[("AWS_REGION_NAME", "ap-south-1")], "ap-south-1")]
    fn a_bedrock_mantle_deployment_is_priced_in_its_region(
        #[case] params: Value,
        #[case] env: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let identity = identity_of(params, json!({}), env).unwrap();

        assert_eq!(
            (identity.region.as_deref(), identity.vertex_location),
            (Some(expected), None)
        );
    }

    /// The gateway's unpriced check passes only a deployment the route prices in whatever region it
    /// is sent to, so it never passes one the route leaves `Deferred` in the region its secrets name.
    #[rstest]
    #[case::a_mantle_row_for_the_default_region_only(json!({"model": "bedrock/mantle/claude-gateway-test"}), r#""bedrock/us-west-2/mantle/claude-gateway-test""#, (false, false))]
    #[case::a_mantle_region_in_its_params_with_its_own_row(json!({"model": "bedrock/mantle/claude-gateway-test", "aws_region_name": "us-west-2"}), r#""bedrock/us-west-2/mantle/claude-gateway-test""#, (true, true))]
    #[case::a_mantle_row_for_every_region(json!({"model": "bedrock/mantle/claude-gateway-test"}), r#""bedrock/mantle/claude-gateway-test""#, (true, true))]
    #[case::a_vertex_ai_location_in_its_params(json!({"model": "vertex_ai/claude-gateway-test", "vertex_location": "europe-west1"}), r#""vertex_ai/claude-gateway-test""#, (true, true))]
    #[case::a_vertex_ai_location_left_to_its_secrets(json!({"model": "vertex_ai/claude-gateway-test"}), r#""vertex_ai/claude-gateway-test""#, (true, true))]
    fn a_deployment_passes_the_unpriced_check_only_if_priced_where_its_secrets_send_it(
        #[case] params: Value,
        #[case] row: &str,
        #[case] expected: (bool, bool),
    ) {
        let cost_map = CostMap::read(
            format!(
                r#"{{{row}: {{"litellm_provider": "{}", "mode": "chat", "input_cost_per_token": 0.001, "output_cost_per_token": 0.01, "supported_regions": ["us-east5", "europe-west1"]}}}}"#,
                match row.contains("vertex_ai") {
                    true => "vertex_ai-anthropic_models",
                    false => "bedrock",
                }
            )
            .as_bytes(),
            None,
            IntegrityLimits::UNCHECKED,
        )
        .unwrap();
        let installed = Arc::new(ArcSwap::from_pointee(cost_map));
        let pricing = CostMapPricing::new(installed.clone(), CostConfig::default());
        let cost_map = installed.load_full();
        let catalog = cost_map.catalog();
        let deployment = deployment(params, json!({"id": "deployment-1"}));
        let secrets = [
            ("AWS_REGION_NAME", "eu-west-1"),
            ("VERTEX_LOCATION", "europe-west1"),
        ];
        let routed = identity(&deployment, catalog, &|name| {
            secrets
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        })
        .is_some_and(|identity| {
            litellm_inference_messages::has_price(
                &pricing,
                &deployment.params.model,
                deployment.params.custom_llm_provider.as_deref(),
                identity,
                &Map::new(),
            )
        });

        assert_eq!(
            (
                priced_wherever_served(&pricing, &deployment, catalog, &Map::new()),
                routed
            ),
            expected
        );
    }

    /// A row without a search price leaves a call that searched `Deferred`, so the unpriced check
    /// fails such a deployment for a request offering web search and passes it for any other.
    #[rstest]
    #[case::no_search_price_and_no_search(
        "anthropic/claude-gateway-test",
        "anthropic",
        false,
        false,
        true
    )]
    #[case::no_search_price_and_a_search(
        "anthropic/claude-gateway-test",
        "anthropic",
        false,
        true,
        false
    )]
    #[case::a_search_price_and_a_search(
        "anthropic/claude-gateway-test",
        "anthropic",
        true,
        true,
        true
    )]
    #[case::vertex_ai_without_a_search_price(
        "vertex_ai/claude-gateway-test",
        "vertex_ai-anthropic_models",
        false,
        true,
        false
    )]
    #[case::vertex_ai_with_a_search_price(
        "vertex_ai/claude-gateway-test",
        "vertex_ai-anthropic_models",
        true,
        true,
        true
    )]
    #[case::azure_ai_without_a_search_price(
        "azure_ai/claude-gateway-test",
        "azure_ai",
        false,
        true,
        false
    )]
    fn a_deployment_passes_the_unpriced_check_for_web_search_only_if_its_row_prices_a_search(
        #[case] model: &str,
        #[case] provider: &str,
        #[case] search_price: bool,
        #[case] searches: bool,
        #[case] expected: bool,
    ) {
        let search = match search_price {
            true => {
                r#", "search_context_cost_per_query": {"search_context_size_low": 0.01, "search_context_size_medium": 0.01, "search_context_size_high": 0.01}"#
            }
            false => "",
        };
        let cost_map = CostMap::read(
            format!(
                r#"{{"{model}": {{"litellm_provider": "{provider}", "mode": "chat", "input_cost_per_token": 0.001, "output_cost_per_token": 0.01{search}}}}}"#
            )
            .as_bytes(),
            None,
            IntegrityLimits::UNCHECKED,
        )
        .unwrap();
        let installed = Arc::new(ArcSwap::from_pointee(cost_map));
        let pricing = CostMapPricing::new(installed.clone(), CostConfig::default());
        let tools = match searches {
            true => json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
            false => json!({}),
        };

        assert_eq!(
            priced_wherever_served(
                &pricing,
                &deployment(
                    json!({"model": model, "vertex_location": "us-east5"}),
                    json!({"id": "deployment-1"})
                ),
                installed.load_full().catalog(),
                tools.as_object().unwrap(),
            ),
            expected
        );
    }

    #[rstest]
    #[case::anthropic("anthropic/claude-opus-5-5")]
    #[case::bedrock_invoke("bedrock/us.anthropic.claude-opus-5-5")]
    fn a_deployment_served_in_one_place_names_no_region(#[case] model: &str) {
        let identity = identity_of(json!({"model": model}), json!({}), &[]).unwrap();

        assert_eq!((identity.region, identity.vertex_location), (None, None));
    }
}
