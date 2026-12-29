//! Pricing a finished Decisions call in Rust, as Python's `completion_cost` prices one: a provider's own figure wins,
//! and otherwise the usage, read the way `decisions_usage` turns it into a `Usage`, is priced over the host's price
//! table on the Decisions channel, so a row's `_decisions` rates are read over its plain ones. A call the route
//! cannot price settles `Deferred`, and the host prices it the old way

use litellm_cost::candidates::{AdjustFacts, CallIdentity, Named, TokenCall, TokenPricing};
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
}

impl PricedDecision<'_> {
    /// What the call cost, `Deferred` when nothing here prices it
    pub(crate) fn cost(&self, pricing: &dyn TokenPricing, at: jiff::Timestamp) -> Cost {
        let Some(usage) = billed_usage(self.provider, self.usage, self.format) else {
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
                deployment_id: identity.deployment_id.clone(),
                ..CallIdentity::default()
            }),
            usage,
            requested_model: Some(self.request_model.into()),
            service_tier: None,
            data_residency: identity.data_residency.clone(),
            vertex_location: identity.vertex_location.as_deref().map(Into::into),
            at,
            adjust: Some(AdjustFacts {
                provider: Some(provider.into()),
                model: None,
                region: None,
            }),
            channel: Channel::Decisions,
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
    };
    matches!(
        priced.cost(pricing, jiff::Timestamp::now()),
        Cost::Priced(_)
    )
}

/// What the call bills: one query for a provider Python prices per query (`QUERY_PRICED_DECISIONS_PROVIDERS`),
/// whatever its usage, and otherwise the tokens of the usage it reported
fn billed_usage(
    provider: DecisionsProvider,
    usage: Option<&DecisionsIRUsage>,
    format: CallerFormat,
) -> Option<TokenUsage> {
    if provider == DecisionsProvider::ParallelAi {
        return Some(TokenUsage {
            queries: 1,
            ..TokenUsage::default()
        });
    }
    usage.map(|usage| token_usage(usage, format))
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
    use litellm_cost::{candidates::price_token_call, receipt::Receipt};
    use litellm_llms_types::formats::decisions::OpenAIDecisionCacheWriteTokensDetails;
    use litellm_model_catalog::{Catalog, CostLookup, KnownNames, LoweredRow, PricingContext};
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    /// Prices over a catalog, whose rows' providers are the known ones
    struct CatalogPricing(Catalog);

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
                config: Default::default(),
            };
            price_token_call(
                &CostLookup::new(&self.0, &context),
                call,
                None::<fn(&str) -> LoweredRow>,
            )
        }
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
        let pricing = CatalogPricing(Catalog::parse(rows.to_string().as_bytes()).unwrap().value);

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
        let pricing = CatalogPricing(Catalog::parse(rows.to_string().as_bytes()).unwrap().value);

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
        }
        .cost(&pricing, jiff::Timestamp::now());

        let Cost::Priced(priced) = cost else {
            panic!("the call is not priced: {cost:?}");
        };
        let total = priced.receipt.total;
        assert!((total - expected).abs() < 1e-12, "{total} vs {expected}");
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
