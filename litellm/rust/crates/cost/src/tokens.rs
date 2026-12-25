//! The `tokens` kind: a chat, Messages or Responses call billed by its prompt and completion tokens, a port of the
//! token path of `completion_cost` (`cost_calculator.py`) for the P1 providers. The first candidate with a row
//! prices the call, as Python's candidate loop moves on only when pricing raises. A rate the row lacks is billed at
//! 0.0 and listed in `defaulted_to_zero`, as Python's `get_model_info` defaults it. Providers and cases not ported
//! yet answer `NotPorted`, so the caller prices them the old way

mod breakdown;
mod custom;
mod rule;

pub use custom::{FlatAmounts, FlatCounts, flat_token_cost};

use crate::adjust::{Adjusted, AdjustmentKey, Discount, Margin, adjust};
use crate::calculate;
use crate::call::CallContext;
use crate::money::Usd;
use crate::priced::Outcome;
use crate::query::{AdjustmentPolicy, Candidate, Kind, PriceSource, Provider, TokensQuery};
use crate::quote::Quote;
use crate::receipt::{PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowRef, RowSource};

use rule::{Lookup, Rule};

pub(crate) fn price<S: RowSource>(source: &S, query: &TokensQuery) -> PriceOutcome {
    let header = &query.header;
    if header.reported.is_some() && !rule::bills_reported_cost(header) {
        return Unpriced::NotPorted(Kind::Tokens).into();
    }
    let no_row = || {
        // Perplexity and xAI bill the cost they report as completion cost on a model no row names
        if let (Some(reported), PriceSource::Catalog) = (&header.reported, &header.source)
            && let Some(completion) = Usd::new(reported.usd)
        {
            return reported_alone(query, completion).into();
        }
        // an Azure AI Model Router deployment no row names bills the routing fee alone
        if let (Some(candidate), PriceSource::Catalog) = (header.candidates.first(), &header.source)
            && query.model_router_fee.is_some()
            && candidate.provider == Provider::AzureAi
            && rule::is_model_router(&candidate.model)
        {
            return match rule::model_router_fee(source, candidate, query) {
                Some(fee) => fee_alone(query, fee).into(),
                None => Unpriced::NotPorted(Kind::Tokens).into(),
            };
        }
        Unpriced::NoRow {
            tried: header.candidates.clone(),
        }
        .into()
    };
    match &header.source {
        PriceSource::FlatPerToken(rates) => custom::price(source, query, rates),
        PriceSource::PerSecond { .. } => Unpriced::NotPorted(Kind::Tokens).into(),
        PriceSource::Row {
            row: at,
            breakdown_by_name,
        } => source
            .row(at)
            .and_then(|row| {
                let lookup = Lookup::Given {
                    breakdown_by_name: *breakdown_by_name,
                };
                header
                    .candidates
                    .iter()
                    .find_map(|candidate| attempt(source, query, candidate, at, row, lookup, None))
            })
            .unwrap_or_else(no_row),
        PriceSource::Catalog => header
            .candidates
            .iter()
            .find_map(|candidate| {
                let at = source.resolve(candidate)?;
                let row = source.row(&at)?;
                attempt(source, query, candidate, &at, row, Lookup::Catalog, None)
            })
            .unwrap_or_else(no_row),
    }
}

/// Usage on a catalog row that Python prices with `generic_cost_per_token` whatever the provider, as
/// `calculate_image_token_cost` and `calculate_transcription_cost` do
pub(crate) fn price_generic_usage<S: RowSource>(
    source: &S,
    query: &TokensQuery,
    kind: Kind,
) -> PriceOutcome {
    price_forced(source, query, kind, Rule::Generic)
}

/// `price_generic_usage` for a kind whose Python calculator also hands `generic_cost_per_token` the call's Vertex AI
/// location, so a regional endpoint bills the row's uplift
pub(crate) fn price_located_usage<S: RowSource>(
    source: &S,
    query: &TokensQuery,
    kind: Kind,
) -> PriceOutcome {
    price_forced(source, query, kind, Rule::GenericAsCalled)
}

/// A token call on a row the caller passed as an override, which `cost_per_token` prices with
/// `generic_cost_per_token` whatever the provider, handing it the call's residency and Vertex AI location
pub(crate) fn price_override_row<S: RowSource>(source: &S, query: &TokensQuery) -> PriceOutcome {
    price_forced(source, query, Kind::Tokens, Rule::GenericAsCalled)
}

fn price_forced<S: RowSource>(
    source: &S,
    query: &TokensQuery,
    kind: Kind,
    rule: Rule,
) -> PriceOutcome {
    let header = &query.header;
    if header.reported.is_some() {
        return Unpriced::NotPorted(kind).into();
    }
    let generic = Some(rule);
    let priced = match &header.source {
        PriceSource::Catalog => header.candidates.iter().find_map(|candidate| {
            let at = source.resolve(candidate)?;
            let row = source.row(&at)?;
            attempt(source, query, candidate, &at, row, Lookup::Catalog, generic)
        }),
        // the row a deployment laid over the catalog row, which Python hands to the same generic pricing
        PriceSource::Row {
            row: at,
            breakdown_by_name,
        } => source.row(at).and_then(|row| {
            let lookup = Lookup::Given {
                breakdown_by_name: *breakdown_by_name,
            };
            header
                .candidates
                .iter()
                .find_map(|candidate| attempt(source, query, candidate, at, row, lookup, generic))
        }),
        PriceSource::FlatPerToken(_) | PriceSource::PerSecond { .. } => {
            return Unpriced::NotPorted(kind).into();
        }
    };
    priced.unwrap_or_else(|| {
        Unpriced::NoRow {
            tried: header.candidates.clone(),
        }
        .into()
    })
}

/// Prices the call under one candidate's row. `None` where Python's pricing raises, so the next candidate is tried
fn attempt<S: RowSource>(
    source: &S,
    query: &TokensQuery,
    candidate: &Candidate,
    at: &RowRef,
    row: &S::Row,
    lookup: Lookup,
    forced: Option<Rule>,
) -> Option<PriceOutcome> {
    let rule = match forced.map_or_else(|| Rule::new(candidate, at, row, lookup, query), Ok) {
        Ok(rule) => rule,
        Err(kind) => return Some(Unpriced::NotPorted(kind).into()),
    };
    let basis = &query.header.basis;
    let call = rule.call(basis, &query.usage, &row.facts().provider_entry)?;
    let usage = rule.billed(&query.usage, row).to_billed_usage();
    let prices = row.prices().for_prompt(usage.prompt_tokens);
    let quote = prices.quote(&call, usage.prompt_tokens);
    let (lines, defaulted_to_zero, prompt, completion) =
        match calculate(prices, row.adjustments(), &usage, &call) {
            Outcome::Priced(priced) => (
                priced.lines,
                priced.missing,
                priced.prompt,
                priced.completion,
            ),
            Outcome::Unpriced { missing } => (Vec::new(), missing, Usd::ZERO, Usd::ZERO),
        };
    let named = source
        .resolve(candidate)
        .and_then(|named| source.row(&named));
    let given = matches!(lookup, Lookup::Given { .. });
    // `chat/providers/perplexity.py` reads its search fee off the row it was handed
    let fee_row = if rule == Rule::Perplexity && given {
        Some(row)
    } else {
        named
    };
    let tools = match fee_row.map(|priced| {
        rule.web_search_fee(&quote_of(priced, &call, usage.prompt_tokens), &query.usage)
    }) {
        Some(Err(kind)) => return Some(Unpriced::NotPorted(kind).into()),
        Some(Ok(fee)) => fee,
        None => Usd::ZERO,
    };
    let (prompt, completion, tools) = match (rule, &query.header.reported) {
        (Rule::Perplexity, None) => (prompt, completion + tools, Usd::ZERO),
        (_, None) => (prompt, completion, tools),
        (Rule::Perplexity, Some(reported)) => (Usd::ZERO, Usd::new(reported.usd)?, Usd::ZERO),
        (Rule::Xai, Some(reported)) => {
            // the ratio comes from the row the model names, whatever row the caller handed over
            let (prompt, completion) = if given {
                named.map_or((Usd::ZERO, Usd::ZERO), |named| {
                    let prices = named.prices().for_prompt(usage.prompt_tokens);
                    match calculate(prices, named.adjustments(), &usage, &call) {
                        Outcome::Priced(priced) => (priced.prompt, priced.completion),
                        Outcome::Unpriced { .. } => (Usd::ZERO, Usd::ZERO),
                    }
                })
            } else {
                (prompt, completion)
            };
            let (prompt, completion) = split_reported(reported.usd, prompt, completion)?;
            (prompt, completion, Usd::ZERO)
        }
        (_, Some(_)) => return Some(Unpriced::NotPorted(Kind::Tokens).into()),
    };
    let (prompt, completion) = if rule == Rule::Vertex {
        rule::vertex_characters(candidate, row, &call, &query.usage, (prompt, completion))
    } else {
        (prompt, completion)
    };
    let completion = completion + rule::song_fee(candidate, row, &query.usage);
    let Some(router_fee) = rule::model_router_fee(source, candidate, query) else {
        return Some(Unpriced::NotPorted(Kind::Tokens).into());
    };
    let prompt = prompt + router_fee;
    let breakdown_row = match lookup {
        Lookup::Given {
            breakdown_by_name: true,
        } => named,
        Lookup::Catalog | Lookup::Given { .. } => Some(row),
    };
    let rates = breakdown_row.map(|counted| {
        let multiplier = breakdown::multiplier(
            counted.adjustments(),
            basis,
            &query.usage,
            &counted.facts().provider_entry,
        );
        breakdown::billed_rates(
            &quote_of(counted, &call, usage.prompt_tokens),
            query.usage.cache_read.explicit,
        )
        .scale(multiplier)
    });
    let receipt = Receipt {
        candidate: Some(candidate.clone()),
        row: Some(at.clone()),
        lines,
        defaulted_to_zero,
        breakdown: rates
            .map(|rates| breakdown::breakdown(&rates, &query.usage, false))
            .unwrap_or_default(),
        rates,
        prompt,
        completion,
        tools,
        additional: Usd::ZERO,
        discount: Discount::default(),
        margin: Margin::default(),
        cache_savings: Some(breakdown::cache_savings(
            &quote,
            &query.usage,
            breakdown::savings_uplift(row.adjustments(), basis),
        )),
        basis: basis.clone(),
        total: 0.0,
    };
    Some(apply_adjustments(source, query, candidate, receipt).into())
}

fn fee_alone(query: &TokensQuery, prompt: Usd) -> Receipt {
    Receipt {
        prompt,
        completion: Usd::ZERO,
        total: prompt.get(),
        ..reported_alone(query, Usd::ZERO)
    }
}

fn reported_alone(query: &TokensQuery, completion: Usd) -> Receipt {
    Receipt {
        candidate: query.header.candidates.first().cloned(),
        row: None,
        lines: Vec::new(),
        defaulted_to_zero: Vec::new(),
        breakdown: crate::receipt::Breakdown::default(),
        rates: None,
        prompt: Usd::ZERO,
        completion,
        tools: Usd::ZERO,
        additional: Usd::ZERO,
        discount: Discount::default(),
        margin: Margin::default(),
        cache_savings: None,
        basis: query.header.basis.clone(),
        total: completion.get(),
    }
}

/// xAI reports one total, attributed to input and output in the ratio the token math gives
/// (`chat/providers/xai.py` `_split_reported_cost`)
fn split_reported(reported: f64, prompt: Usd, completion: Usd) -> Option<(Usd, Usd)> {
    let priced = prompt.get() + completion.get();
    if priced <= 0.0 {
        return Some((Usd::ZERO, Usd::new(reported)?));
    }
    let input = reported * prompt.get() / priced;
    Some((Usd::new(input)?, Usd::new(reported - input)?))
}

fn quote_of<'a>(row: &'a impl LoweredRow, call: &CallContext, prompt_tokens: u64) -> Quote<'a> {
    row.prices()
        .for_prompt(prompt_tokens)
        .quote(call, prompt_tokens)
}

/// Applies the discount and margin the query asks for and settles the total
fn apply_adjustments<S: RowSource>(
    source: &S,
    query: &TokensQuery,
    candidate: &Candidate,
    receipt: Receipt,
) -> Receipt {
    let original = receipt.original();
    let Adjusted {
        cost,
        discount,
        margin,
    } = match &query.header.adjustments {
        AdjustmentPolicy::None => Adjusted {
            cost: original,
            discount: Discount::default(),
            margin: Margin::default(),
        },
        AdjustmentPolicy::Apply {
            provider,
            model,
            region,
        } => adjust(
            source.discounts(),
            source.margins(),
            original,
            &AdjustmentKey {
                provider: provider.as_deref(),
                model: Some(model.as_deref().unwrap_or(&candidate.model)),
                region: region.as_deref(),
            },
        ),
    };
    Receipt {
        discount,
        margin,
        total: cost,
        ..receipt
    }
}

#[cfg(test)]
mod parity {
    //! Parity with Python's `completion_cost` on the P1 providers' Claude rows. `fixtures/tokens_parity.json` was captured
    //! once from Python (f631dbd13213, `LITELLM_LOCAL_MODEL_COST_MAP=True`): each case holds the row it priced,
    //! the billed usage the adapter hands over, and the total, the stored cost breakdown and the prompt-caching savings
    //! Python computed. Every value must match to the last bit

    use rstest::rstest;
    use serde_json::Value;

    use super::price;
    use crate::adjust::MarginRule;
    use crate::call::{InferenceGeo, Speed};
    use crate::price::{SearchContextSize, ServiceTier};
    use crate::query::{
        AdjustmentPolicy, Basis, CacheReads, CacheWrites, Header, Modalities, PriceSource,
        Provider, TokenUsage, TokensQuery, WebSearchUse,
    };
    use crate::receipt::{PriceOutcome, Receipt};
    use crate::testing::{TestSource, basis, candidate, fixture_row, row_ref};

    const FIXTURE: &str = include_str!("../fixtures/tokens_parity.json");

    /// The key of a `requested_model_info_override` row, beside the catalog row its candidate names
    const GIVEN: &str = "requested_model_info_override";

    fn case(name: &str) -> Value {
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == name)
            .unwrap_or_else(|| panic!("no fixture case {name}"))
            .clone()
    }

    fn count(value: &Value) -> u64 {
        value.as_u64().unwrap_or(0)
    }

    fn usage(written: &Value) -> TokenUsage {
        TokenUsage {
            prompt_tokens: count(&written["prompt_tokens"]),
            input: Modalities {
                text: count(&written["input"]["text"]),
                ..Modalities::default()
            },
            cache_read: CacheReads {
                text: count(&written["cache_read"]["text"]),
                ..CacheReads::default()
            },
            cache_write: CacheWrites {
                default: count(&written["cache_write"]["default"]),
                one_hour: count(&written["cache_write"]["one_hour"]),
                twelve_hours: 0,
            },
            output: Modalities {
                text: count(&written["output"]["text"]),
                ..Modalities::default()
            },
            reasoning: count(&written["reasoning"]),
            web_search: written.get("web_search").map(|search| WebSearchUse {
                requests: count(&search["requests"]),
                context: search.get("context").map(|size| match size.as_str() {
                    Some("low") => SearchContextSize::Low,
                    Some("high") => SearchContextSize::High,
                    _ => SearchContextSize::Medium,
                }),
            }),
            speed: written.get("speed").map(|_| Speed::Fast),
            inference_geo: written
                .get("inference_geo")
                .and_then(Value::as_str)
                .map(InferenceGeo::new),
            ..TokenUsage::default()
        }
    }

    fn margin(rule: &Value) -> MarginRule {
        match rule {
            Value::Number(percent) => MarginRule::Percent(percent.as_f64().unwrap()),
            split => MarginRule::Split {
                percentage: split.get("percentage").and_then(Value::as_f64),
                fixed_amount: split.get("fixed_amount").and_then(Value::as_f64),
            },
        }
    }

    fn priced(case: &Value) -> Receipt {
        let provider: Provider = case["provider"].as_str().unwrap().parse().unwrap();
        let model = case["model"].as_str().unwrap();
        let discounts: Vec<(&str, f64)> = case["discount"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, fraction)| (key.as_str(), fraction.as_f64().unwrap()))
            .collect();
        let margins = case["margin"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, rule)| (key.clone(), margin(rule)))
            .collect();
        let (source, price_source) = match case.get("named_row") {
            Some(named) => (
                TestSource::with_row(model, fixture_row(named))
                    .and_row(GIVEN, fixture_row(&case["row"])),
                PriceSource::Row {
                    row: row_ref(GIVEN),
                    breakdown_by_name: true,
                },
            ),
            None => (
                TestSource::with_row(model, fixture_row(&case["row"])),
                PriceSource::Catalog,
            ),
        };
        let source = source.with_discounts(&discounts).with_margins(margins);
        let query = TokensQuery {
            header: Header {
                candidates: vec![candidate(provider.clone(), model)],
                source: price_source,
                basis: Basis {
                    service_tier: match case["service_tier"].as_str() {
                        Some("priority") => ServiceTier::Priority,
                        _ => ServiceTier::Standard,
                    },
                    vertex_location: case["vertex_location"].as_str().map(Into::into),
                    ..basis()
                },
                adjustments: AdjustmentPolicy::Apply {
                    provider: Some(provider.to_string().into()),
                    model: None,
                    region: None,
                },
                reported: None,
            },
            usage: usage(&case["usage"]),
            requested_model: None,
            model_router_fee: None,
        };
        match price(&source, &query) {
            PriceOutcome::Priced(receipt) => *receipt,
            PriceOutcome::Unpriced(unpriced) => panic!("unpriced: {unpriced:?}"),
        }
    }

    fn number(value: &Value) -> f64 {
        value.as_f64().unwrap()
    }

    #[rstest]
    #[case::anthropic_plain("anthropic_plain")]
    #[case::anthropic_cache_read("anthropic_cache_read")]
    #[case::anthropic_cache_write_5m("anthropic_cache_write_5m")]
    #[case::anthropic_cache_write_1h("anthropic_cache_write_1h")]
    #[case::anthropic_cache_mixed("anthropic_cache_mixed")]
    #[case::anthropic_geo_us("anthropic_geo_us")]
    #[case::anthropic_geo_global("anthropic_geo_global")]
    #[case::anthropic_speed_fast("anthropic_speed_fast")]
    #[case::anthropic_speed_fast_geo_us("anthropic_speed_fast_geo_us")]
    #[case::anthropic_over_100k("anthropic_over_100k")]
    #[case::anthropic_service_tier_priority("anthropic_service_tier_priority")]
    #[case::anthropic_service_tier_without_tier_prices(
        "anthropic_service_tier_without_tier_prices"
    )]
    #[case::anthropic_web_search("anthropic_web_search")]
    #[case::anthropic_discount("anthropic_discount")]
    #[case::anthropic_model_pattern_discount("anthropic_model_pattern_discount")]
    #[case::anthropic_margin_percent("anthropic_margin_percent")]
    #[case::anthropic_discount_and_fixed_margin("anthropic_discount_and_fixed_margin")]
    #[case::anthropic_fixed_margin_only("anthropic_fixed_margin_only")]
    #[case::bedrock_claude_platform_geo_us("bedrock_claude_platform_geo_us")]
    #[case::bedrock_claude_platform_web_search_high("bedrock_claude_platform_web_search_high")]
    #[case::bedrock_claude_platform_web_search_zero_requests(
        "bedrock_claude_platform_web_search_zero_requests"
    )]
    #[case::bedrock_over_200k("bedrock_over_200k")]
    #[case::vertex_global("vertex_global")]
    #[case::vertex_regional("vertex_regional")]
    #[case::vertex_regional_over_100k_web_search("vertex_regional_over_100k_web_search")]
    #[case::azure_ai_plain("azure_ai_plain")]
    #[case::azure_ai_over_100k("azure_ai_over_100k")]
    fn rust_prices_the_call_as_main_did(#[case] name: &str) {
        let case = case(name);
        let expected = &case["expected"];
        let stored = &expected["breakdown"];
        let rates = &stored["billed_token_rates"];

        let receipt = priced(&case);
        let billed = receipt.rates.unwrap();

        assert_eq!(receipt.total, number(&expected["total"]));
        assert_eq!(receipt.prompt.get(), number(&stored["input_cost"]));
        assert_eq!(receipt.completion.get(), number(&stored["output_cost"]));
        assert_eq!(
            receipt.tools.get(),
            number(&stored["cost_for_built_in_tools_cost_usd_dollar"])
        );
        assert_eq!(receipt.original(), number(&stored["original_cost"]));
        assert_eq!(
            receipt.discount.percent,
            number(&stored["discount_percent"])
        );
        assert_eq!(receipt.discount.amount, number(&stored["discount_amount"]));
        assert_eq!(receipt.margin.percent, number(&stored["margin_percent"]));
        assert_eq!(receipt.margin.fixed, number(&stored["margin_fixed_amount"]));
        assert_eq!(receipt.margin.total, number(&stored["margin_total_amount"]));
        assert_eq!(
            receipt.breakdown.cache_read,
            number(&stored["cache_read_cost"])
        );
        assert_eq!(
            receipt.breakdown.cache_creation,
            number(&stored["cache_creation_cost"])
        );
        assert_eq!(
            receipt.breakdown.reasoning,
            number(&stored["reasoning_cost"])
        );
        assert_eq!(
            [
                billed.input,
                billed.output,
                billed.cache_read,
                billed.cache_write,
                billed.cache_write_one_hour,
                billed.reasoning,
            ],
            [
                "input",
                "output",
                "cache_read",
                "cache_write",
                "cache_write_1h",
                "reasoning"
            ]
            .map(|key| number(&rates[key]))
        );
        assert_eq!(
            receipt.cache_savings,
            Some(number(&expected["cache_savings"]))
        );
        assert!(receipt.defaulted_to_zero.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::call::{InferenceGeo, Speed};
    use crate::money::Multiplier;
    use crate::price::{Adjustments, Meter, Uplift};
    use crate::query::{Provider, TokenUsage};
    use crate::row::{Provenance, ProviderEntry, RowFacts};
    use crate::testing::{TestRow, TestSource, candidate, row_ref, text_row, tokens_query, usage};

    #[rstest]
    #[case::split_in_the_token_ratio(1.0, 3.0, Some((0.5, 1.5)))]
    #[case::nothing_priced_bills_the_output(0.0, 0.0, Some((0.0, 2.0)))]
    fn a_reported_total_is_split_as_the_token_math_splits(
        #[case] prompt: f64,
        #[case] completion: f64,
        #[case] expected: Option<(f64, f64)>,
    ) {
        let split = split_reported(
            2.0,
            Usd::new(prompt).unwrap(),
            Usd::new(completion).unwrap(),
        );
        assert_eq!(
            split.map(|(input, output)| (input.get(), output.get())),
            expected
        );
    }

    fn priced(outcome: PriceOutcome) -> Receipt {
        match outcome {
            PriceOutcome::Priced(receipt) => *receipt,
            PriceOutcome::Unpriced(unpriced) => panic!("unpriced: {unpriced:?}"),
        }
    }

    fn uplifted_row() -> TestRow {
        TestRow {
            adjustments: Adjustments::new([
                (Uplift::Speed(Speed::Fast), Multiplier::new(2.0).unwrap()),
                (
                    Uplift::InferenceGeo(InferenceGeo::new("us")),
                    Multiplier::new(1.5).unwrap(),
                ),
            ]),
            ..text_row(1.0, 4.0)
        }
    }

    fn fast_us() -> TokenUsage {
        TokenUsage {
            speed: Some(Speed::Fast),
            inference_geo: Some(InferenceGeo::new("US")),
            ..usage(100, 10)
        }
    }

    #[rstest]
    #[case::anthropic_applies_speed_and_geo(Provider::Anthropic, ProviderEntry::Readable, 420.0)]
    #[case::bedrock_applies_geo_only(Provider::Bedrock, ProviderEntry::Readable, 210.0)]
    #[case::vertex_applies_neither(Provider::VertexAi, ProviderEntry::Readable, 140.0)]
    #[case::azure_ai_applies_neither(Provider::AzureAi, ProviderEntry::Readable, 140.0)]
    #[case::anthropic_skips_both_when_one_value_is_unreadable(
        Provider::Anthropic,
        ProviderEntry::Unreadable([Uplift::Speed(Speed::Fast)].into()),
        140.0
    )]
    fn speed_and_geo_apply_by_provider(
        #[case] provider: Provider,
        #[case] entry: ProviderEntry,
        #[case] expected: f64,
    ) {
        let row = TestRow {
            facts: RowFacts {
                provider_entry: entry,
                ..RowFacts::default()
            },
            ..uplifted_row()
        };
        let source = TestSource::with_row("claude-opus-4-8", row);
        let receipt = priced(price(
            &source,
            &tokens_query(provider, "claude-opus-4-8", fast_us()),
        ));

        assert_eq!(receipt.total, expected);
        assert_eq!(
            receipt.total,
            receipt
                .lines
                .iter()
                .map(|line| line.amount.get())
                .sum::<f64>()
        );
    }

    #[rstest]
    fn bedrock_with_an_unreadable_geo_value_moves_to_the_next_candidate() {
        let broken = TestRow {
            facts: RowFacts {
                provider_entry: ProviderEntry::NotAMapping,
                ..RowFacts::default()
            },
            ..uplifted_row()
        };
        let source = TestSource::with_row("broken", broken).and_row("fallback", text_row(2.0, 0.0));
        let query = TokensQuery {
            header: crate::query::Header {
                candidates: vec![
                    candidate(Provider::Bedrock, "broken"),
                    candidate(Provider::Bedrock, "fallback"),
                ],
                ..tokens_query(Provider::Bedrock, "broken", fast_us()).header
            },
            ..tokens_query(Provider::Bedrock, "broken", fast_us())
        };
        let receipt = priced(price(&source, &query));

        assert_eq!(receipt.row, Some(row_ref("fallback")));
        assert_eq!(receipt.total, 200.0);
    }

    #[rstest]
    fn bedrock_geo_is_skipped_for_a_registered_row() {
        let source = TestSource::with_row("claude", uplifted_row())
            .with_provenance("claude", Provenance::Registered);
        let receipt = priced(price(
            &source,
            &tokens_query(Provider::Bedrock, "claude", fast_us()),
        ));

        assert_eq!(receipt.total, 140.0);
    }

    #[rstest]
    fn the_breakdown_rates_carry_every_uplift_whatever_the_provider() {
        let source = TestSource::with_row("claude", uplifted_row());
        let receipt = priced(price(
            &source,
            &tokens_query(Provider::AzureAi, "claude", fast_us()),
        ));

        assert_eq!(receipt.total, 140.0);
        let rates = receipt.rates.unwrap();
        assert_eq!((rates.input, rates.output), (3.0, 12.0));
    }

    #[rstest]
    fn the_first_candidate_with_a_row_prices_even_when_it_lacks_rates() {
        let source =
            TestSource::with_row("second", text_row(1.0, 1.0)).and_row("first", TestRow::default());
        let query = TokensQuery {
            header: crate::query::Header {
                candidates: vec![
                    candidate(Provider::Anthropic, "missing"),
                    candidate(Provider::Anthropic, "first"),
                    candidate(Provider::Anthropic, "second"),
                ],
                ..tokens_query(Provider::Anthropic, "first", usage(10, 10)).header
            },
            ..tokens_query(Provider::Anthropic, "first", usage(10, 10))
        };
        let receipt = priced(price(&source, &query));

        assert_eq!(receipt.row, Some(row_ref("first")));
        assert_eq!(receipt.total, 0.0);
        assert_eq!(
            receipt.defaulted_to_zero,
            [Meter::TEXT_INPUT, Meter::TEXT_OUTPUT]
        );
    }

    #[rstest]
    #[case::gemini_song_row("gemini", true, 3, 0.75)]
    #[case::gemini_image_row("gemini", false, 3, 0.0)]
    #[case::no_song("gemini", true, 0, 0.0)]
    #[case::another_provider("mistral", true, 3, 0.0)]
    fn a_gemini_song_row_bills_each_song_at_its_flat_output_price(
        #[case] provider: &str,
        #[case] bills_each_song: bool,
        #[case] songs: u64,
        #[case] expected: f64,
    ) {
        let provider = Provider::Other(provider.into());
        let row = TestRow {
            facts: crate::row::RowFacts {
                bills_each_song,
                ..Default::default()
            },
            ..crate::testing::unit_row(&[(
                Meter::Output(crate::price::OutputUnit::Image(None)),
                0.25,
            )])
        };
        let source = TestSource::with_row("song", row);
        let spent = TokenUsage {
            generated_songs: songs,
            ..usage(0, 0)
        };
        let receipt = priced(price(&source, &tokens_query(provider, "song", spent)));

        assert_eq!(receipt.total, expected);
    }

    #[rstest]
    #[case::each_side_by_character("medlm", Some(4_000.0), Some(2_000.0), false, 0.0012 + 0.001)]
    #[case::a_side_not_counted_bills_tokens("medlm", None, Some(2_000.0), false, 0.001 + 0.001)]
    #[case::past_128k_tokens_without_that_price_bills_tokens(
        "medlm",
        Some(600_000.0),
        Some(2_000.0),
        false,
        0.001 + 0.001
    )]
    #[case::a_token_priced_model_ignores_characters(
        "claude",
        Some(4_000.0),
        Some(2_000.0),
        false,
        0.001 + 0.001
    )]
    #[case::a_deployment_row_bills_any_model_by_character(
        "claude",
        Some(4_000.0),
        Some(2_000.0),
        true,
        0.0012 + 0.001
    )]
    fn vertex_bills_a_counted_side_by_character(
        #[case] model: &str,
        #[case] prompt: Option<f64>,
        #[case] completion: Option<f64>,
        #[case] any_model: bool,
        #[case] expected: f64,
    ) {
        let row = crate::testing::unit_row(&[
            (Meter::TEXT_INPUT, 1e-6),
            (Meter::TEXT_OUTPUT, 2e-6),
            (Meter::Input(crate::price::InputUnit::Character), 3e-7),
            (Meter::Output(crate::price::OutputUnit::Character), 5e-7),
        ]);
        let source = TestSource::with_row(model, row);
        let spent = TokenUsage {
            vertex_characters: Some(crate::query::VertexCharacters {
                prompt,
                completion,
                completion_tokens: 500,
                any_model,
            }),
            ..usage(1_000, 500)
        };
        let receipt = priced(price(
            &source,
            &tokens_query(Provider::VertexAi, model, spent),
        ));

        assert_eq!(receipt.total, expected);
    }

    #[rstest]
    #[case::under_128k(1_000, 500, 1_000.0 * 1e-6 + 500.0 * 2e-6)]
    #[case::prompt_past_128k(200_000, 500, 200_000.0 * 3e-6 + 500.0 * 2e-6)]
    #[case::completion_past_128k(1_000, 200_000, 1_000.0 * 1e-6 + 200_000.0 * 5e-6)]
    fn vertex_bills_a_row_with_128k_token_prices_by_each_reported_count(
        #[case] prompt_tokens: u64,
        #[case] completion_tokens: u64,
        #[case] expected: f64,
    ) {
        let row = TestRow {
            prices: crate::testing::prices(&[
                (
                    Meter::TEXT_INPUT,
                    crate::price::ServiceTier::Standard,
                    crate::testing::BASE,
                    1e-6,
                ),
                (
                    Meter::TEXT_OUTPUT,
                    crate::price::ServiceTier::Standard,
                    crate::testing::BASE,
                    2e-6,
                ),
                (
                    Meter::TEXT_INPUT,
                    crate::price::ServiceTier::Standard,
                    crate::testing::over(128_000),
                    3e-6,
                ),
                (
                    Meter::TEXT_OUTPUT,
                    crate::price::ServiceTier::Standard,
                    crate::testing::over(128_000),
                    5e-6,
                ),
            ]),
            ..TestRow::default()
        };
        let source = TestSource::with_row("claude", row);
        let spent = TokenUsage {
            vertex_characters: Some(crate::query::VertexCharacters {
                completion_tokens,
                ..Default::default()
            }),
            ..usage(prompt_tokens, completion_tokens)
        };
        let receipt = priced(price(
            &source,
            &tokens_query(Provider::VertexAi, "claude", spent),
        ));

        assert_eq!(receipt.total, expected);
    }

    #[rstest]
    #[case::a_router_named_model_owes_the_fee("model-router/gpt", None, 1_000.0 * 1e-6 + 1_000.0 * 1e-7)]
    #[case::a_routed_request_owes_the_fee("gpt", Some("my-model_router"), 1_000.0 * 1e-6 + 1_000.0 * 1e-7)]
    #[case::the_fee_entry_already_carries_it("model_router", Some("model-router"), 1_000.0 * 1e-7)]
    #[case::a_request_past_the_router_owes_nothing("gpt", Some("gpt"), 1_000.0 * 1e-6)]
    #[case::a_router_deployment_no_row_names_bills_the_fee_alone("model-router-prod", None, 1_000.0 * 1e-7)]
    fn azure_ai_adds_the_model_router_fee_to_the_prompt_cost_once(
        #[case] model: &str,
        #[case] request_model: Option<&str>,
        #[case] expected_prompt: f64,
    ) {
        let priced_row = crate::testing::unit_row(&[(Meter::TEXT_INPUT, 1e-6)]);
        let fee_row = crate::testing::unit_row(&[(Meter::TEXT_INPUT, 1e-7)]);
        let source = TestSource::with_row("gpt", priced_row.clone())
            .and_row("model-router/gpt", priced_row)
            .and_row("model_router", fee_row);
        let query = TokensQuery {
            model_router_fee: Some(crate::query::ModelRouterFee {
                request_model: request_model.map(Into::into),
            }),
            ..tokens_query(Provider::AzureAi, model, usage(1_000, 0))
        };
        let receipt = priced(price(&source, &query));

        assert_eq!(receipt.prompt.get(), expected_prompt);
    }

    #[rstest]
    fn no_candidate_with_a_row_is_unpriced() {
        let source = TestSource::default();
        let query = tokens_query(Provider::Anthropic, "missing", usage(10, 10));

        assert_eq!(
            price(&source, &query),
            Unpriced::NoRow {
                tried: vec![candidate(Provider::Anthropic, "missing")]
            }
            .into()
        );
    }

    #[rstest]
    #[case::vertex_gemini(Provider::VertexAi, "gemini-3-pro")]
    #[case::azure_model_router(Provider::AzureAi, "model-router")]
    fn a_provider_or_model_not_ported_yet_is_left_to_python(
        #[case] provider: Provider,
        #[case] model: &str,
    ) {
        let source = TestSource::with_row(model, text_row(1.0, 1.0));
        assert_eq!(
            price(&source, &tokens_query(provider, model, usage(10, 10))),
            Unpriced::NotPorted(Kind::Tokens).into()
        );
    }

    #[rstest]
    fn a_reported_cost_is_left_to_python() {
        let source = TestSource::with_row("claude", text_row(1.0, 1.0));
        let query = tokens_query(Provider::Anthropic, "claude", usage(10, 10));
        let reported = TokensQuery {
            header: crate::query::Header {
                reported: Some(crate::query::ReportedCost {
                    source: "usage.cost".into(),
                    usd: 1.0,
                }),
                ..query.header.clone()
            },
            ..query
        };
        assert_eq!(
            price(&source, &reported),
            Unpriced::NotPorted(Kind::Tokens).into()
        );
    }

    #[rstest]
    fn without_an_adjustment_policy_the_total_is_the_original_cost() {
        let source = TestSource::with_row("claude", text_row(1.0, 1.0))
            .with_discounts(&[("anthropic", 0.5)]);
        let query = tokens_query(Provider::Anthropic, "claude", usage(10, 10));
        let unadjusted = TokensQuery {
            header: crate::query::Header {
                adjustments: AdjustmentPolicy::None,
                ..query.header.clone()
            },
            ..query.clone()
        };

        assert_eq!(priced(price(&source, &unadjusted)).total, 20.0);
        assert_eq!(priced(price(&source, &query)).total, 10.0);
    }

    #[rstest]
    #[case::breakdown_off_the_given_row(false, true, Some(3.0))]
    #[case::breakdown_off_the_named_row(true, true, Some(1.0))]
    #[case::no_named_row_no_breakdown(true, false, None)]
    fn a_given_row_prices_the_total(
        #[case] breakdown_by_name: bool,
        #[case] named_row: bool,
        #[case] breakdown_input_rate: Option<f64>,
    ) {
        let given = TestSource::with_row("override", text_row(3.0, 3.0));
        let source = if named_row {
            given.and_row("claude", text_row(1.0, 1.0))
        } else {
            given
        };
        let query = tokens_query(Provider::Anthropic, "claude", usage(10, 0));
        let query = TokensQuery {
            header: crate::query::Header {
                source: PriceSource::Row {
                    row: row_ref("override"),
                    breakdown_by_name,
                },
                ..query.header
            },
            ..query
        };
        let receipt = priced(price(&source, &query));

        assert_eq!(receipt.total, 30.0);
        assert_eq!(receipt.rates.map(|rates| rates.input), breakdown_input_rate);
    }

    #[rstest]
    #[case::split_in_the_named_rows_ratio(true, (1.0, 3.0))]
    #[case::no_named_row_bills_the_output(false, (0.0, 4.0))]
    fn xai_splits_a_reported_total_on_a_given_row_by_the_named_row(
        #[case] named_row: bool,
        #[case] expected: (f64, f64),
    ) {
        let given = TestSource::with_row("override", text_row(3.0, 3.0));
        let source = if named_row {
            given.and_row("grok", text_row(1.0, 3.0))
        } else {
            given
        };
        let query = tokens_query(Provider::Other("xai".into()), "grok", usage(10, 10));
        let query = TokensQuery {
            header: crate::query::Header {
                source: PriceSource::Row {
                    row: row_ref("override"),
                    breakdown_by_name: true,
                },
                reported: Some(crate::query::ReportedCost {
                    source: "usage.cost".into(),
                    usd: 4.0,
                }),
                ..query.header
            },
            ..query
        };
        let receipt = priced(price(&source, &query));

        assert_eq!((receipt.prompt.get(), receipt.completion.get()), expected);
    }

    #[rstest]
    #[case::openai_discounts_the_window_the_call_names("openai", Some("2h"), 15.0)]
    #[case::openai_bills_an_unknown_window_in_full("openai", Some("24h"), 30.0)]
    #[case::openai_bills_no_window_in_full("openai", None, 30.0)]
    #[case::a_provider_whose_rule_never_reads_the_window("deepseek", Some("2h"), 30.0)]
    fn only_the_openai_rule_reads_the_completion_window(
        #[case] provider: &str,
        #[case] window: Option<&str>,
        #[case] expected: f64,
    ) {
        let half = crate::money::Multiplier::from(
            crate::money::DiscountMultiplier::new(0.5).expect("a discount"),
        );
        let row = TestRow {
            adjustments: crate::price::Adjustments::new([(
                crate::price::Uplift::CompletionWindow(crate::call::CompletionWindow::TwoHours),
                half,
            )]),
            ..text_row(1.0, 2.0)
        };
        let source = TestSource::with_row("gpt", row);
        let query = tokens_query(Provider::Other(provider.into()), "gpt", usage(10, 10));
        let query = TokensQuery {
            header: crate::query::Header {
                basis: crate::query::Basis {
                    completion_window: window.map(Into::into),
                    ..query.header.basis
                },
                ..query.header
            },
            ..query
        };
        let receipt = priced(price(&source, &query));

        assert_eq!(receipt.total, expected);
    }

    #[rstest]
    fn the_generic_rule_prices_a_given_row_whatever_the_provider() {
        let source = TestSource::with_row("override", text_row(3.0, 2.0));
        let query = tokens_query(Provider::Other("dashscope".into()), "qwen", usage(10, 10));
        let query = TokensQuery {
            header: crate::query::Header {
                source: PriceSource::Row {
                    row: row_ref("override"),
                    breakdown_by_name: true,
                },
                ..query.header
            },
            ..query
        };
        let receipt = priced(price_override_row(&source, &query));

        assert_eq!(receipt.total, 50.0);
    }
}
