//! Pricing a finished Decisions call in Rust, as Python's `completion_cost` prices one: a provider's own figure wins,
//! and otherwise the usage, read the way `decisions_usage` turns it into a `Usage`, is priced over the host's price
//! table on the Decisions channel, so a row's `_decisions` rates are read over its plain ones. A call the route
//! cannot price settles `Deferred`, and the host prices it the old way

use litellm_cost::candidates::{AdjustFacts, CallIdentity, Named, TokenCall, TokenPricing};
use litellm_cost::money::Usd;
use litellm_cost::price::Channel;
use litellm_cost::query::{CacheReads, CacheWrites, Modalities, TokenUsage};
use litellm_host::interceptors::{Cost, PricedCost};
use litellm_inference::pricing::PricingIdentity;
use litellm_llms_types::formats::decisions::DecisionsIRUsage;

use crate::{
    prepare::{self, CallerFormat},
    provider::DecisionsProvider,
};

/// One finished call to price
pub(crate) struct PricedDecision<'a> {
    pub(crate) provider: DecisionsProvider,
    /// The model the route sent
    pub(crate) request_model: &'a str,
    /// The model the provider's answer names
    pub(crate) response_model: Option<&'a str>,
    pub(crate) identity: &'a PricingIdentity,
    /// The usage the provider reported, if it did
    pub(crate) usage: Option<&'a DecisionsIRUsage>,
    pub(crate) format: CallerFormat,
    /// What the provider says the call cost
    pub(crate) reported: Option<ReportedCost>,
}

/// A provider's own figure for a call
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReportedCost {
    pub(crate) amount: Usd,
    /// Whether the config's discount and margin apply to it
    adjusted: bool,
}

impl ReportedCost {
    /// The cost the provider's config reads, billed as it is, or the `usage.cost` a System One answer shows its
    /// caller (`billed_usage_cost`), which `cost_discount_config` applies to but for Fireworks AI
    /// (`PROVIDERS_BILLED_AT_REPORTED_COST`). Perplexity bills from its own usage fields
    pub(crate) fn of(
        provider: DecisionsProvider,
        provider_cost: Option<f64>,
        usage: Option<&DecisionsIRUsage>,
        format: CallerFormat,
    ) -> Option<Self> {
        if let Some(amount) = provider_cost.and_then(Usd::new) {
            return Some(Self {
                amount,
                adjusted: false,
            });
        }
        if format == CallerFormat::OpenAi || provider == DecisionsProvider::Perplexity {
            return None;
        }
        let cost = usage?.extra.get("cost")?;
        let amount = cost.get("total_cost").unwrap_or(cost).as_f64()?;
        Some(Self {
            amount: Usd::new(amount)?,
            adjusted: provider != DecisionsProvider::FireworksAi,
        })
    }
}

impl PricedDecision<'_> {
    /// What the call cost, `Deferred` when nothing here prices it
    pub(crate) fn cost(&self, pricing: &dyn TokenPricing, at: jiff::Timestamp) -> Cost {
        let usage = billed_usage(self.provider, self.usage, self.format);
        let Some(usage) = usage.or_else(|| self.reported.map(|_| TokenUsage::default())) else {
            return Cost::Deferred;
        };
        pricing
            .price(self.token_call(usage, at))
            .map_or(Cost::Deferred, |receipt| {
                Cost::Priced(Box::new(PricedCost {
                    receipt,
                    service_tier: None,
                    data_residency: self.identity.data_residency.clone(),
                    output_tokens: None,
                }))
            })
    }

    fn token_call(&self, usage: TokenUsage, at: jiff::Timestamp) -> TokenCall {
        let identity = self.identity;
        let provider: &'static str = self.provider.into();
        TokenCall {
            named: Named::Call(CallIdentity {
                provider: provider.to_owned(),
                request_model: Some(self.request_model.to_owned()),
                response_model: self.response_model.map(str::to_owned),
                base_model: identity.base_model.clone(),
                deployment_id: identity
                    .deployment_id
                    .clone()
                    .filter(|_| self.reported.is_none()),
                ..CallIdentity::default()
            }),
            usage,
            requested_model: Some(self.request_model.into()),
            service_tier: None,
            data_residency: identity.data_residency.clone(),
            vertex_location: identity.vertex_location.as_deref().map(Into::into),
            at,
            adjust: self
                .reported
                .is_none_or(|reported| reported.adjusted)
                .then(|| AdjustFacts {
                    provider: Some(provider.into()),
                    model: None,
                    region: None,
                }),
            channel: Channel::Decisions,
            reported: self.reported.map(|reported| reported.amount),
        }
    }
}

/// Whether `pricing` prices a call to `model` named and identified as the route names and identifies it when it
/// prices the answer. A call it holds no price for is left `Deferred` unless its provider reports what it cost
pub fn has_price(
    pricing: &dyn TokenPricing,
    model: &str,
    custom_llm_provider: Option<&str>,
    identity: &PricingIdentity,
) -> bool {
    let Ok((provider, upstream_model)) = prepare::ported(model, custom_llm_provider) else {
        return false;
    };
    let Ok(model) = provider
        .config(upstream_model)
        .canonical_model(upstream_model)
    else {
        return false;
    };
    let usage = DecisionsIRUsage {
        input_tokens: 1,
        output_tokens: 1,
        ..DecisionsIRUsage::default()
    };
    let priced = PricedDecision {
        provider,
        request_model: &model,
        response_model: None,
        identity,
        usage: Some(&usage),
        format: CallerFormat::OpenAi,
        reported: None,
    };
    matches!(
        priced.cost(pricing, jiff::Timestamp::now()),
        Cost::Priced(_)
    )
}

/// What the call bills: one query for a provider Python prices per query (`QUERY_PRICED_DECISIONS_PROVIDERS`), and
/// otherwise the tokens of the usage it reported. An answer that tells no usage bills nothing
fn billed_usage(
    provider: DecisionsProvider,
    usage: Option<&DecisionsIRUsage>,
    format: CallerFormat,
) -> Option<TokenUsage> {
    let usage = usage?;
    if provider == DecisionsProvider::ParallelAi {
        return Some(TokenUsage {
            queries: 1,
            ..TokenUsage::default()
        });
    }
    Some(token_usage(usage, format))
}

/// The billed quantities of `usage`, as `billed_usage` reads the `Usage` that `decisions_usage` builds: the input
/// tokens are the prompt with the cache reads and writes in it, and the output tokens are all text. Only the OpenAI
/// shape reports the lifetime of its cache writes: the 30 minute ones and the writes no lifetime covers bill at the
/// default write rate, and the 12 hour ones at their own
pub(crate) fn token_usage(usage: &DecisionsIRUsage, format: CallerFormat) -> TokenUsage {
    let (thirty_minutes, twelve_hours) = match (format, &usage.cache_write_tokens_details) {
        (CallerFormat::OpenAi, Some(details)) => (details.ttl_30m_tokens, details.ttl_12h_tokens),
        _ => (0, 0),
    };
    let unattributed = usage
        .cache_write_tokens
        .saturating_sub(thirty_minutes)
        .saturating_sub(twelve_hours);
    TokenUsage {
        prompt_tokens: usage.input_tokens,
        input: Modalities {
            text: usage
                .input_tokens
                .saturating_sub(usage.cached_tokens)
                .saturating_sub(usage.cache_write_tokens),
            ..Modalities::default()
        },
        cache_read: CacheReads {
            text: usage.cached_tokens,
            ..CacheReads::default()
        },
        cache_write: CacheWrites {
            default: unattributed.saturating_add(thirty_minutes),
            one_hour: 0,
            twelve_hours,
        },
        output: Modalities {
            text: usage.output_tokens,
            ..Modalities::default()
        },
        ..TokenUsage::default()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use litellm_cost::{
        adjust::{CostConfig, Discounts},
        candidates::price_token_call,
        receipt::Receipt,
    };
    use litellm_llms_types::formats::decisions::OpenAIDecisionCacheWriteTokensDetails;
    use litellm_model_catalog::{Catalog, CostLookup, KnownNames, LoweredRow, PricingContext};
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    /// Prices over a catalog, whose rows' providers are the known ones
    struct CatalogPricing(Catalog, Discounts);

    impl TokenPricing for CatalogPricing {
        fn price(&self, call: TokenCall) -> Option<Receipt> {
            let context = PricingContext {
                rules: self.0.capability_rules().clone(),
                names: KnownNames {
                    providers: self
                        .0
                        .served_entries()
                        .filter_map(|(_, row)| row.get("litellm_provider")?.as_str())
                        .map(str::to_owned)
                        .collect(),
                    renamed_models: Default::default(),
                },
                config: Arc::new(CostConfig {
                    discounts: self.1.clone(),
                    ..CostConfig::default()
                }),
            };
            price_token_call(
                &CostLookup::new(&self.0, &context),
                call,
                None::<fn(&str) -> LoweredRow>,
            )
        }
    }

    fn catalog_pricing(
        rows: &serde_json::Value,
        discounts: impl IntoIterator<Item = (String, f64)>,
    ) -> CatalogPricing {
        CatalogPricing(
            Catalog::parse(rows.to_string().as_bytes()).unwrap().value,
            Discounts::new(discounts),
        )
    }

    #[rstest]
    #[case::a_row_with_decisions_rates("hosted_vllm/judge", None, true)]
    #[case::a_provider_named_apart("judge", Some("hosted_vllm"), true)]
    #[case::a_model_with_no_row("hosted_vllm/unlisted", None, false)]
    #[case::a_provider_not_ported("anthropic/judge", None, false)]
    fn a_call_has_a_price_when_the_route_would_price_its_usage(
        #[case] model: &str,
        #[case] custom_llm_provider: Option<&str>,
        #[case] priced: bool,
    ) {
        let rows = json!({"hosted_vllm/judge": {
            "litellm_provider": "hosted_vllm",
            "mode": "decisions",
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_decisions": 5e-7,
            "output_cost_per_token": 4e-6,
        }});
        let pricing = catalog_pricing(&rows, []);

        assert_eq!(
            has_price(
                &pricing,
                model,
                custom_llm_provider,
                &PricingIdentity::default()
            ),
            priced
        );
    }

    fn cached_rates() -> serde_json::Value {
        json!({
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 9e-6,
            "cache_read_input_token_cost": 3e-7,
            "cache_creation_input_token_cost": 4e-6,
        })
    }

    fn judge_rates(mut rates: serde_json::Value) -> serde_json::Value {
        rates["input_cost_per_token"] = 2e-6.into();
        rates["output_cost_per_token"] = 1e-5.into();
        rates
    }

    fn eu_uplift(mut rates: serde_json::Value) -> serde_json::Value {
        rates["input_cost_per_token"] = 3e-6.into();
        rates["output_cost_per_token"] = 9e-6.into();
        rates["regional_processing_uplift_multiplier_eu"] = 1.1.into();
        rates
    }

    fn cached_usage() -> DecisionsIRUsage {
        DecisionsIRUsage {
            input_tokens: 1000,
            output_tokens: 20,
            cached_tokens: 300,
            cache_write_tokens: 200,
            ..DecisionsIRUsage::default()
        }
    }

    #[rstest]
    #[case::bivia(
        DecisionsProvider::Bivia,
        "dec-1",
        json!({"input_cost_per_token": 4.2e-8, "output_cost_per_token": 0.0}),
        DecisionsIRUsage { input_tokens: 1000, output_tokens: 20, cached_tokens: 300, ..DecisionsIRUsage::default() },
        None,
        4.2e-5
    )]
    #[case::eevo(
        DecisionsProvider::Eevo,
        "eevo-1",
        json!({"input_cost_per_token": 4.2e-8, "output_cost_per_token": 0.0}),
        DecisionsIRUsage { input_tokens: 412, ..DecisionsIRUsage::default() },
        None,
        1.7304e-5
    )]
    #[case::azure(
        DecisionsProvider::Azure,
        "judge",
        cached_rates(),
        cached_usage(),
        None,
        0.00257
    )]
    #[case::gemini(
        DecisionsProvider::Gemini,
        "judge",
        cached_rates(),
        cached_usage(),
        None,
        0.00257
    )]
    #[case::databricks(
        DecisionsProvider::Databricks,
        "judge",
        cached_rates(),
        cached_usage(),
        None,
        0.00257
    )]
    #[case::fireworks(
        DecisionsProvider::FireworksAi, "judge", judge_rates(json!({})), cached_usage(), None, 0.0019
    )]
    #[case::fireworks_with_cache_rates(
        DecisionsProvider::FireworksAi,
        "judge",
        judge_rates(json!({"cache_read_input_token_cost": 2e-7, "cache_creation_input_token_cost": 2.5e-6})),
        cached_usage(),
        Some("eu"),
        0.00176
    )]
    #[case::perplexity(
        DecisionsProvider::Perplexity, "judge", judge_rates(json!({})), cached_usage(), None, 0.0022
    )]
    #[case::perplexity_bills_cache_writes_as_input(
        DecisionsProvider::Perplexity,
        "judge",
        judge_rates(json!({"cache_read_input_token_cost": 2e-7, "cache_creation_input_token_cost": 2.5e-6})),
        cached_usage(),
        Some("eu"),
        0.00166
    )]
    #[case::perplexity_charges_cache_writes_at_decisions_rates(
        DecisionsProvider::Perplexity,
        "judge",
        judge_rates(json!({
            "input_cost_per_token_decisions": 3e-6,
            "output_cost_per_token_decisions": 2e-5,
            "cache_read_input_token_cost_decisions": 3e-7,
            "cache_creation_input_token_cost_decisions": 4e-6,
        })),
        DecisionsIRUsage { output_tokens: 10, ..cached_usage() },
        None,
        0.00259
    )]
    #[case::laya_is_free(
        DecisionsProvider::Laya,
        "english",
        json!({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}),
        cached_usage(),
        None,
        0.0
    )]
    #[case::a_cache_rate_alone_bills_nothing(
        DecisionsProvider::HostedVllm,
        "judge",
        json!({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0, "cache_read_input_token_cost": 1e-6}),
        cached_usage(),
        None,
        0.0
    )]
    #[case::databricks_ai_decide_is_free(
        DecisionsProvider::Databricks,
        "ai_decide",
        json!({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}),
        cached_usage(),
        None,
        0.0
    )]
    #[case::gemini_over_its_token_threshold(
        DecisionsProvider::Gemini,
        "judge",
        json!({"input_cost_per_token": 3e-6, "output_cost_per_token": 9e-6, "input_cost_per_token_above_200k_tokens": 6e-6}),
        DecisionsIRUsage { input_tokens: 300_000, output_tokens: 20, ..DecisionsIRUsage::default() },
        None,
        1.80018
    )]
    #[case::azure_with_no_residency_uplift(
        DecisionsProvider::Azure, "judge", eu_uplift(json!({})), cached_usage(), Some("eu"), 0.00318
    )]
    #[case::azure_with_a_residency_uplift_on_decisions_rates(
        DecisionsProvider::Azure,
        "judge",
        eu_uplift(json!({"input_cost_per_token_decisions": 1e-6})),
        cached_usage(),
        Some("eu"),
        0.001298
    )]
    #[case::vertex_ai(
        DecisionsProvider::VertexAi,
        "judge",
        cached_rates(),
        cached_usage(),
        None,
        0.00257
    )]
    #[case::vertex_ai_over_its_token_threshold(
        DecisionsProvider::VertexAi,
        "judge",
        json!({"input_cost_per_token": 3e-6, "output_cost_per_token": 9e-6, "input_cost_per_token_above_200k_tokens": 6e-6}),
        DecisionsIRUsage { input_tokens: 300_000, output_tokens: 20, ..DecisionsIRUsage::default() },
        None,
        1.80018
    )]
    #[case::vertex_ai_with_no_residency_uplift(
        DecisionsProvider::VertexAi, "judge", eu_uplift(json!({})), cached_usage(), Some("eu"), 0.00318
    )]
    #[case::hosted_vllm_with_a_residency_uplift(
        DecisionsProvider::HostedVllm, "judge", eu_uplift(json!({})), cached_usage(), Some("eu"), 0.003498
    )]
    fn a_call_is_priced_at_its_rows_rates_as_python_prices_it(
        #[case] provider: DecisionsProvider,
        #[case] model: &str,
        #[case] mut row: serde_json::Value,
        #[case] usage: DecisionsIRUsage,
        #[case] data_residency: Option<&str>,
        #[case] expected: f64,
    ) {
        let name: &str = provider.into();
        row["litellm_provider"] = name.into();
        row["mode"] = "decisions".into();
        let rows = json!({format!("{name}/{model}"): row});
        let pricing = catalog_pricing(&rows, []);

        let cost = PricedDecision {
            provider,
            request_model: model,
            response_model: Some(model),
            identity: &PricingIdentity {
                data_residency: data_residency.map(str::to_owned),
                ..PricingIdentity::default()
            },
            usage: Some(&usage),
            format: CallerFormat::OpenAi,
            reported: None,
        }
        .cost(&pricing, jiff::Timestamp::now());

        let Cost::Priced(priced) = cost else {
            panic!("the call is not priced: {cost:?}");
        };
        let total = priced.receipt.total;
        assert!((total - expected).abs() < 1e-12, "{total} vs {expected}");
    }

    /// Python's cost, its split and its discount, for a 1,000 token prompt and 10 output tokens
    #[rstest]
    #[case::shown_to_the_caller("hosted_vllm/j", None, json!(1e-4), CallerFormat::SystemOne, (9e-5, 0.0, 9e-5, 1e-5))]
    #[case::shown_as_a_total("hosted_vllm/j", None, json!({"total_cost": 1e-4}), CallerFormat::SystemOne, (9e-5, 0.0, 9e-5, 1e-5))]
    #[case::beside_a_price("openrouter/clef", None, json!({"total_cost": 1e-4}), CallerFormat::SystemOne, (1e-4, 1e-4, 0.0, 0.0))]
    #[case::per_query("parallel_ai/decision", None, json!(1e-4), CallerFormat::SystemOne, (1e-4, 1e-4, 0.0, 0.0))]
    #[case::fireworks_has_no_discount("fireworks_ai/rune", None, json!(1e-4), CallerFormat::SystemOne, (1e-4, 1e-4, 0.0, 0.0))]
    #[case::nothing("fireworks_ai/rune", None, json!(0), CallerFormat::SystemOne, (0.0, 0.0, 0.0, 0.0))]
    #[case::below_zero("fireworks_ai/rune", None, json!(-1.0), CallerFormat::SystemOne, (3.78e-5, 4.2e-5, 0.0, 4.2e-6))]
    #[case::text("fireworks_ai/rune", None, json!("1e-4"), CallerFormat::SystemOne, (3.78e-5, 4.2e-5, 0.0, 4.2e-6))]
    #[case::perplexity("perplexity/decider", None, json!(1e-4), CallerFormat::SystemOne, (2e-5, 2e-5, 0.0, 0.0))]
    #[case::not_in_an_openai_answer("fireworks_ai/rune", None, json!(1e-4), CallerFormat::OpenAi, (3.78e-5, 4.2e-5, 0.0, 4.2e-6))]
    #[case::stated("openrouter/judge", Some(1e-4), json!(1e-4), CallerFormat::OpenAi, (1e-4, 0.0, 1e-4, 0.0))]
    #[case::stated_beside_a_price("openrouter/clef", Some(1e-4), json!(1e-4), CallerFormat::OpenAi, (1e-4, 1e-4, 0.0, 0.0))]
    #[case::stated_below_zero("openrouter/clef", Some(-1.0), json!(-1.0), CallerFormat::OpenAi, (1.92e-4, 1.92e-4, 0.0, 0.0))]
    fn the_providers_own_figure_bills_as_python_bills_it(
        #[case] model: &str,
        #[case] provider_cost: Option<f64>,
        #[case] usage_cost: serde_json::Value,
        #[case] format: CallerFormat,
        #[case] expected: (f64, f64, f64, f64),
    ) {
        let rows = json!({
            "fireworks_ai/rune": {"litellm_provider": "fireworks_ai", "mode": "decisions", "input_cost_per_token": 4.2e-8, "output_cost_per_token": 0.0},
            "openrouter/clef": {"litellm_provider": "openrouter", "mode": "decisions", "input_cost_per_token": 1.92e-7, "output_cost_per_token": 0.0},
            "parallel_ai/decision": {"litellm_provider": "parallel_ai", "mode": "decisions", "input_cost_per_query": 1e-3},
            "perplexity/decider": {"litellm_provider": "perplexity", "mode": "decisions", "input_cost_per_token": 2e-8, "output_cost_per_token": 0.0},
            "hosted_vllm/other": {"litellm_provider": "hosted_vllm", "mode": "decisions", "input_cost_per_token": 1e-6},
            "dep": {"litellm_provider": "hosted_vllm", "mode": "decisions", "input_cost_per_token": 2e-6, "output_cost_per_token": 1e-5},
        });
        let discounts = ["hosted_vllm", "fireworks_ai"].map(|name| (name.to_owned(), 0.1));
        let (provider, request_model) = prepare::ported(model, None).unwrap();
        let usage = DecisionsIRUsage {
            input_tokens: 1000,
            output_tokens: 10,
            extra: [("cost".to_owned(), usage_cost)].into_iter().collect(),
            ..DecisionsIRUsage::default()
        };

        let cost = PricedDecision {
            provider,
            request_model,
            response_model: Some("zz"),
            identity: &PricingIdentity {
                deployment_id: (model == "hosted_vllm/j").then(|| "dep".to_owned()),
                ..PricingIdentity::default()
            },
            usage: Some(&usage),
            format,
            reported: ReportedCost::of(provider, provider_cost, Some(&usage), format),
        }
        .cost(&catalog_pricing(&rows, discounts), jiff::Timestamp::now());

        let Cost::Priced(priced) = cost else {
            panic!("the call is not priced: {cost:?}");
        };
        let receipt = priced.receipt;
        let billed = [
            receipt.total,
            receipt.prompt.get(),
            receipt.completion.get(),
            receipt.discount.amount,
        ];
        let picodollars = |amount: f64| (amount * 1e12).round();
        assert_eq!(
            billed.map(picodollars),
            <[f64; 4]>::from(expected).map(picodollars)
        );
    }

    /// Python's cost for a reported 1e-4, and whether it splits it by the model's prices
    #[rstest]
    #[case::the_served_model("a", "b", None, 8e-5, true)]
    #[case::the_served_model_of_an_unlisted_one("u", "b", None, 8e-5, true)]
    #[case::the_requested_model("a", "u", None, 5e-5, true)]
    #[case::a_served_model_with_no_charge("a", "zero", None, 7e-5, false)]
    #[case::an_unlisted_model("u", "other", None, 9e-5, false)]
    #[case::the_base_model("a", "b", Some("hosted_vllm/base"), 6e-5, false)]
    fn a_reported_cost_takes_the_discount_of_the_model_python_prices(
        #[case] request_model: &str,
        #[case] response_model: &str,
        #[case] base_model: Option<&str>,
        #[case] total: f64,
        #[case] split: bool,
    ) {
        let row = json!({"litellm_provider": "hosted_vllm", "mode": "decisions", "input_cost_per_token": 2e-6, "output_cost_per_token": 1e-5});
        let free = json!({"litellm_provider": "hosted_vllm", "mode": "decisions", "input_cost_per_token": 0.0, "output_cost_per_token": 0.0});
        let rows = json!({"hosted_vllm/a": row, "hosted_vllm/b": row, "hosted_vllm/zero": free});
        let discounts = [
            ("a", 0.5),
            ("b", 0.2),
            ("u", 0.1),
            ("zero", 0.3),
            ("base", 0.4),
        ]
        .map(|(model, fraction)| (format!("hosted_vllm/{model}"), fraction));
        let usage = DecisionsIRUsage {
            input_tokens: 1000,
            output_tokens: 10,
            extra: [("cost".to_owned(), json!(1e-4))].into_iter().collect(),
            ..DecisionsIRUsage::default()
        };
        let provider = DecisionsProvider::HostedVllm;

        let cost = PricedDecision {
            provider,
            request_model,
            response_model: Some(response_model),
            identity: &PricingIdentity {
                base_model: base_model.map(str::to_owned),
                ..PricingIdentity::default()
            },
            usage: Some(&usage),
            format: CallerFormat::SystemOne,
            reported: ReportedCost::of(provider, None, Some(&usage), CallerFormat::SystemOne),
        }
        .cost(&catalog_pricing(&rows, discounts), jiff::Timestamp::now());

        let Cost::Priced(priced) = cost else {
            panic!("the call is not priced: {cost:?}");
        };
        let receipt = priced.receipt;
        assert!((receipt.total - total).abs() < 1e-12, "{}", receipt.total);
        assert_eq!(receipt.prompt > Usd::ZERO, split);
    }

    /// Python's input cost for a reported 1e-4 on a Vertex AI model that is not Claude
    #[rstest]
    fn a_reported_cost_on_vertex_ai_is_split_by_the_models_prices() {
        let rows = json!({"vertex_ai/judge": {"litellm_provider": "vertex_ai", "mode": "decisions", "input_cost_per_token": 2e-6, "output_cost_per_token": 1e-5}});
        let usage = DecisionsIRUsage {
            input_tokens: 1000,
            output_tokens: 10,
            extra: [("cost".to_owned(), json!(1e-4))].into_iter().collect(),
            ..DecisionsIRUsage::default()
        };
        let provider = DecisionsProvider::VertexAi;

        let cost = PricedDecision {
            provider,
            request_model: "judge",
            response_model: None,
            identity: &PricingIdentity::default(),
            usage: Some(&usage),
            format: CallerFormat::SystemOne,
            reported: ReportedCost::of(provider, None, Some(&usage), CallerFormat::SystemOne),
        }
        .cost(&catalog_pricing(&rows, []), jiff::Timestamp::now());

        let Cost::Priced(priced) = cost else {
            panic!("the call is not priced: {cost:?}");
        };
        assert_eq!((priced.receipt.prompt.get() * 1e12).round(), 95_238_095.0);
    }

    fn usage() -> DecisionsIRUsage {
        DecisionsIRUsage {
            input_tokens: 1000,
            output_tokens: 20,
            cached_tokens: 300,
            cache_write_tokens: 200,
            cache_write_tokens_details: Some(OpenAIDecisionCacheWriteTokensDetails {
                ttl_30m_tokens: 50,
                ttl_12h_tokens: 120,
                extra: Default::default(),
            }),
            reasoning_tokens: 7,
            extra: Default::default(),
        }
    }

    #[rstest]
    #[case::openai_reads_write_lifetimes(CallerFormat::OpenAi, 80, 120)]
    #[case::system_one_reports_none(CallerFormat::SystemOne, 200, 0)]
    fn the_usage_bills_as_python_reads_it(
        #[case] format: CallerFormat,
        #[case] default_writes: u64,
        #[case] twelve_hour_writes: u64,
    ) {
        let billed = token_usage(&usage(), format);

        assert_eq!(billed.prompt_tokens, 1000);
        assert_eq!(billed.input.text, 500);
        assert_eq!(billed.cache_read.text, 300);
        assert_eq!(billed.cache_write.default, default_writes);
        assert_eq!(billed.cache_write.twelve_hours, twelve_hour_writes);
        assert_eq!(billed.output.text, 20);
        assert_eq!(billed.reasoning, 0);
    }

    #[rstest]
    #[case::lifetimes_within_the_writes(200, 50, 120, 80)]
    #[case::lifetimes_beyond_the_writes(200, 150, 120, 150)]
    #[case::writes_no_lifetime_covers(200, 0, 0, 200)]
    fn default_writes_are_the_unattributed_and_30_minute_ones(
        #[case] writes: u64,
        #[case] thirty_minutes: u64,
        #[case] twelve_hours: u64,
        #[case] default_writes: u64,
    ) {
        let billed = token_usage(
            &DecisionsIRUsage {
                input_tokens: 1000,
                cache_write_tokens: writes,
                cache_write_tokens_details: Some(OpenAIDecisionCacheWriteTokensDetails {
                    ttl_30m_tokens: thirty_minutes,
                    ttl_12h_tokens: twelve_hours,
                    extra: Default::default(),
                }),
                ..DecisionsIRUsage::default()
            },
            CallerFormat::OpenAi,
        );

        assert_eq!(
            (billed.cache_write.default, billed.cache_write.twelve_hours),
            (default_writes, twelve_hours)
        );
    }

    #[rstest]
    fn reads_and_writes_beyond_the_prompt_leave_no_input() {
        let billed = token_usage(
            &DecisionsIRUsage {
                input_tokens: 100,
                cached_tokens: 90,
                cache_write_tokens: 30,
                ..DecisionsIRUsage::default()
            },
            CallerFormat::SystemOne,
        );

        assert_eq!(billed.input.text, 0);
    }
}
