//! What each provider branch of Python's `cost_per_token` adds on top of `generic_cost_per_token`: which uplifts the
//! total carries and how the web search tool is billed. Anthropic multiplies speed then geo
//! (`llms/anthropic/cost_calculation.py`), Bedrock multiplies geo when it looked the row up by name
//! (`llms/bedrock/cost_calculation.py`), Vertex multiplies its regional endpoint uplift, Azure AI nothing. Bedrock
//! Mantle has no branch of its own, so Python prices it with `generic_cost_per_token` alone and bills its web search per
//! call, as Bedrock does for a row it did not look up by name

use std::num::NonZeroU64;

use crate::call::{CallContext, InferenceGeo};
use crate::money::Usd;
use crate::price::{
    Band, Channel, InputUnit, Meter, OutputUnit, Price, SearchContextSize, ServiceTier, Uplift,
    WallClock, When,
};
use crate::priced::Quantity;
use crate::query::{Basis, Candidate, Kind, Modalities, Provider, TokenUsage, TokensQuery};
use crate::quote::Quote;
use crate::row::{LoweredRow, Provenance, ProviderEntry, RowRef, RowSource};

/// How the row was reached: by the candidate's name, or handed in by the caller
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lookup {
    Catalog,
    Given { breakdown_by_name: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    Anthropic,
    /// `geo` is false when Python priced a registered or caller-given row through `generic_cost_per_token`
    Bedrock {
        geo: bool,
    },
    Vertex,
    AzureAi,
    /// A provider whose calculator is `generic_cost_per_token` on the row and nothing else
    Generic,
    /// `generic_cost_per_token` on the row with no service tier, as the Fireworks AI, DeepSeek, and Tencent
    /// branches of `_provider_cost` call it
    GenericStandardTier,
    /// the `openai` branch of `_provider_cost`, and `_cost_map_row_cost` for a provider without a branch of its own: the generic
    /// token math with the call's data residency
    GenericWithResidency,
    /// `generic_cost_per_token` handed every fact of the call, as the override row path of `cost_per_token` hands
    /// it: the data residency and the Vertex AI location both reach the price
    GenericAsCalled,
    /// `chat/providers/dashscope.py`: every prompt token that is not a cache read or write bills as text, and
    /// every completion token that is not reasoning bills as output text
    Dashscope,
    /// `chat/providers/perplexity.py`: base rates whatever the prompt size, text cache reads, citation tokens, and
    /// each search at the low context price, which Python adds to the completion cost
    Perplexity,
    /// the `lemonade` branch of `_provider_cost`: a local model bills nothing
    Lemonade,
    /// `chat/providers/xai.py` token math: the completion details are dropped, so reasoning and every output
    /// modality bill at the output text price
    Xai,
}

/// `vertex_ai/cost_calculator.py` `cost_router`: the models Vertex prices by token instead of by character
const VERTEX_TOKEN_PRICED: [&str; 7] = [
    "claude",
    "llama",
    "mistral",
    "jamba",
    "codestral",
    "gemma",
    "gemini-2",
];

/// `vertex_ai.py` `models_without_dynamic_pricing`
const VERTEX_WITHOUT_128K_PRICING: [&str; 3] = ["gemini-1.0-pro", "gemini-pro", "gemini-2"];

/// `chat/providers/{deepseek,tencent,amazon_nova,databricks,fireworks_ai}.py`
const GENERIC_PROVIDERS: [&str; 5] = [
    "deepseek",
    "tencent",
    "amazon_nova",
    "databricks",
    "fireworks_ai",
];

const STANDARD_TIER_PROVIDERS: [&str; 3] = ["deepseek", "tencent", "fireworks_ai"];

const OVER_128K: Band = Band::OverPromptTokens(NonZeroU64::new(128_000).unwrap());

fn lists_reasoning_price(row: &impl LoweredRow) -> bool {
    row.prices()
        .flat()
        .get(&Price::online(
            Meter::Output(OutputUnit::ReasoningToken),
            When::default(),
        ))
        .is_some()
}

/// Whether the provider that prices the call bills the cost it reported: Perplexity bills it whole as completion
/// cost and xAI splits it by the token math
pub(super) fn bills_reported_cost(header: &crate::query::Header) -> bool {
    header.candidates.first().is_some_and(|candidate| {
        matches!(&candidate.provider, Provider::Other(name) if matches!(name.as_str(), "perplexity" | "xai"))
    })
}

impl Rule {
    /// `Err` names the kind the caller has to price the old way
    pub(super) fn new(
        candidate: &Candidate,
        at: &RowRef,
        row: &impl LoweredRow,
        lookup: Lookup,
        query: &TokensQuery,
    ) -> Result<Self, Kind> {
        if bills_seconds(row) {
            return Err(Kind::Tokens);
        }
        let model = &*candidate.model;
        let web_search = query.usage.web_search.is_some();
        match &candidate.provider {
            Provider::Anthropic => Ok(Self::Anthropic),
            Provider::Other(name) if name == "anthropic_google_cloud" => Ok(Self::Anthropic),
            Provider::Bedrock => Ok(Self::Bedrock {
                geo: lookup == Lookup::Catalog && at.provenance != Provenance::Registered,
            }),
            Provider::BedrockMantle => Ok(Self::Bedrock { geo: false }),
            Provider::VertexAi
                if (query.usage.vertex_characters.is_none()
                    && (!VERTEX_TOKEN_PRICED.iter().any(|name| model.contains(name))
                        || prices_above_128k(row)))
                    || (web_search && !model.to_lowercase().contains("claude")) =>
            {
                Err(Kind::Tokens)
            }
            Provider::VertexAi => Ok(Self::Vertex),
            Provider::AzureAi
                if query.model_router_fee.is_none()
                    && (is_model_router(model)
                        || query
                            .requested_model
                            .as_deref()
                            .is_some_and(is_model_router)) =>
            {
                Err(Kind::Tokens)
            }
            Provider::AzureAi => Ok(Self::AzureAi),
            Provider::Other(name)
                if !web_search && STANDARD_TIER_PROVIDERS.contains(&name.as_str()) =>
            {
                Ok(Self::GenericStandardTier)
            }
            Provider::Other(name) if !web_search && GENERIC_PROVIDERS.contains(&name.as_str()) => {
                Ok(Self::Generic)
            }
            Provider::Other(name)
                if !web_search && matches!(name.as_str(), "openai" | "together_ai" | "groq") =>
            {
                Ok(Self::GenericWithResidency)
            }
            Provider::Other(name) if name == "gemini" && !web_search => Ok(Self::Generic),
            Provider::Other(name) if name == "lemonade" => Ok(Self::Lemonade),
            Provider::Other(name) if name == "perplexity" => Ok(Self::Perplexity),
            Provider::Other(name)
                if name == "azure"
                    && !web_search
                    && !is_model_router(model)
                    && !query
                        .requested_model
                        .as_deref()
                        .is_some_and(is_model_router) =>
            {
                Ok(Self::Generic)
            }
            Provider::Other(name)
                if !web_search
                    && matches!(
                        name.as_str(),
                        "dashscope" | "qwencloud" | "qwen_ai_platform"
                    ) =>
            {
                Ok(Self::Dashscope)
            }
            Provider::Other(name) if name == "xai" && !web_search => Ok(Self::Xai),
            // a Gemini web search and an Azure model router call, which the arms above turned away
            Provider::Other(name) if matches!(name.as_str(), "gemini" | "azure") => {
                Err(Kind::Tokens)
            }
            Provider::Other(_) if !web_search => Ok(Self::GenericWithResidency),
            Provider::Other(_) => Err(Kind::Tokens),
        }
    }

    /// The usage the provider's calculator hands to the generic token math
    pub(super) fn billed(self, usage: &TokenUsage, row: &impl LoweredRow) -> TokenUsage {
        match self {
            Self::Dashscope => TokenUsage {
                input: Modalities {
                    text: usage.prompt_tokens.saturating_sub(
                        usage.cache_read.text
                            + usage.cache_read.audio
                            + usage.cache_read.image
                            + usage.cache_write.default
                            + usage.cache_write.one_hour
                            + usage.cache_write.twelve_hours,
                    ),
                    ..Modalities::default()
                },
                output: Modalities {
                    text: usage.reported_completion().saturating_sub(usage.reasoning),
                    ..Modalities::default()
                },
                ..usage.clone()
            },
            Self::Lemonade => TokenUsage::default(),
            Self::Perplexity => {
                let cached = usage.cache_read.text.min(usage.prompt_tokens);
                // reasoning bills apart only on a row that prices it, and otherwise inside the completion count
                let reasoning = if lists_reasoning_price(row) {
                    usage.reasoning
                } else {
                    0
                };
                TokenUsage {
                    prompt_tokens: 0,
                    input: Modalities {
                        text: usage.prompt_tokens - cached,
                        ..Modalities::default()
                    },
                    cache_read: crate::query::CacheReads {
                        text: cached,
                        ..Default::default()
                    },
                    cache_write: Default::default(),
                    output: Modalities {
                        text: usage.reported_completion().saturating_sub(reasoning),
                        ..Modalities::default()
                    },
                    reasoning,
                    ..usage.clone()
                }
            }
            Self::Xai => TokenUsage {
                output: Modalities {
                    // a usage whose total is not prompt plus completion reports reasoning beside the completion
                    text: usage.reported_completion()
                        + match usage.total_tokens {
                            Some(total)
                                if total != usage.prompt_tokens + usage.reported_completion() =>
                            {
                                usage.reasoning
                            }
                            Some(_) | None => 0,
                        },
                    ..Modalities::default()
                },
                reasoning: 0,
                ..usage.clone()
            },
            Self::Anthropic
            | Self::Bedrock { .. }
            | Self::Vertex
            | Self::AzureAi
            | Self::Generic
            | Self::GenericStandardTier
            | Self::GenericWithResidency
            | Self::GenericAsCalled => usage.clone(),
        }
    }

    /// The call facts the total is priced with. `None` where Python raises reading the geo multiplier
    pub(super) fn call(
        self,
        basis: &Basis,
        usage: &TokenUsage,
        entry: &ProviderEntry,
    ) -> Option<CallContext> {
        let geo = billed_geo(usage);
        let unreadable =
            |uplift: Option<Uplift>| uplift.is_some_and(|uplift| entry.rejects(&uplift));
        let geo_raises = unreadable(geo.clone().map(Uplift::InferenceGeo));
        let speed_raises = unreadable(usage.speed.map(Uplift::Speed));
        let base = CallContext {
            tier: basis.service_tier,
            channel: Channel::Online,
            residency: None,
            fedramp_endpoint: false,
            non_global_endpoint: false,
            speed: None,
            inference_geo: None,
            completion_window: None,
            at: basis.at,
            overlay: None,
        };
        match self {
            Self::Anthropic if geo_raises || speed_raises => Some(base),
            Self::Anthropic => Some(CallContext {
                speed: usage.speed,
                inference_geo: geo,
                ..base
            }),
            Self::Bedrock { geo: true } if geo_raises => None,
            Self::Bedrock { geo: true } => Some(CallContext {
                inference_geo: geo,
                ..base
            }),
            Self::Bedrock { geo: false } | Self::AzureAi | Self::Generic | Self::Lemonade => {
                Some(base)
            }
            // these calculators hand the token math no service tier
            Self::Perplexity | Self::Dashscope | Self::Xai | Self::GenericStandardTier => {
                Some(CallContext {
                    tier: Default::default(),
                    ..base
                })
            }
            Self::GenericWithResidency => Some(CallContext {
                residency: basis.residency(),
                fedramp_endpoint: basis.fedramp(),
                completion_window: basis.window(),
                ..base
            }),
            Self::Vertex => Some(CallContext {
                non_global_endpoint: basis.non_global_endpoint(),
                ..base
            }),
            Self::GenericAsCalled => Some(CallContext {
                residency: basis.residency(),
                fedramp_endpoint: basis.fedramp(),
                non_global_endpoint: basis.non_global_endpoint(),
                completion_window: basis.window(),
                ..base
            }),
        }
    }

    /// The web search tool fee. Anthropic, Vertex and Azure AI bill each reported request at the medium context
    /// price. Bedrock bills each reported request at the requested context size. `Err` where Python would read the price off the served model's row instead
    pub(super) fn web_search_fee(self, quote: &Quote<'_>, usage: &TokenUsage) -> Result<Usd, Kind> {
        let Some(used) = usage.web_search else {
            return Ok(Usd::ZERO);
        };
        if self == Self::Lemonade {
            return Ok(Usd::ZERO);
        }
        let rate = |size| {
            quote
                .rate(&Meter::WebSearch(size))
                .map(|rate| rate.unit_price)
        };
        if self == Self::Perplexity {
            return Ok(rate(SearchContextSize::Low)
                .map_or(Usd::ZERO, |rate| rate * Quantity::Count(used.requests)));
        }
        match self {
            Self::Generic
            | Self::GenericStandardTier
            | Self::GenericWithResidency
            | Self::GenericAsCalled
            | Self::Dashscope
            | Self::Lemonade
            | Self::Perplexity
            | Self::Xai => Err(Kind::Tokens),
            Self::Bedrock { .. } => {
                let size = used.context.unwrap_or(SearchContextSize::Medium);
                Ok(rate(size).map_or(Usd::ZERO, |rate| rate * Quantity::Count(used.requests)))
            }
            Self::Anthropic | Self::Vertex | Self::AzureAi => {
                let priced = [
                    SearchContextSize::Low,
                    SearchContextSize::Medium,
                    SearchContextSize::High,
                ]
                .into_iter()
                .any(|size| rate(size).is_some());
                if !priced {
                    return Err(Kind::Tokens);
                }
                Ok(rate(SearchContextSize::Medium)
                    .map_or(Usd::ZERO, |rate| rate * Quantity::Count(used.requests)))
            }
        }
    }
}

/// `get_provider_specific_geo_multiplier` reads no geo for a global or unknown one
pub(super) fn billed_geo(usage: &TokenUsage) -> Option<InferenceGeo> {
    usage
        .inference_geo
        .clone()
        .filter(|geo| !matches!(geo.as_str(), "global" | "not_available"))
}

const ROUTER_FEE_ENTRIES: [&str; 2] = ["model-router", "model_router"];

fn router_fee_entry(model: &str) -> Option<&'static str> {
    let model = model.to_lowercase();
    let entry = model.strip_prefix("azure_ai/").unwrap_or(&model);
    ROUTER_FEE_ENTRIES.into_iter().find(|name| *name == entry)
}

/// `chat/providers/azure_ai.py` `cost_per_token`: the routing fee on the reported prompt, once, when the priced
/// or the requested name is a Model Router name. A call priced as the fee entry itself already carries it.
/// `None` when the fee applies and no row lists it, where Python raises
pub(super) fn model_router_fee<S: RowSource>(
    source: &S,
    candidate: &Candidate,
    query: &TokensQuery,
) -> Option<Usd> {
    let Some(asked) = &query.model_router_fee else {
        return Some(Usd::ZERO);
    };
    let model = &*candidate.model;
    if candidate.provider != Provider::AzureAi || router_fee_entry(model).is_some() {
        return Some(Usd::ZERO);
    }
    let routed = if is_model_router(model) {
        model
    } else {
        match asked.request_model.as_deref() {
            Some(requested) if is_model_router(requested) => requested,
            _ => return Some(Usd::ZERO),
        }
    };
    let entry = Candidate {
        model: router_fee_entry(routed).unwrap_or("model_router").into(),
        provider: Provider::AzureAi,
    };
    let row = source.row(&source.resolve(&entry)?)?;
    let rate = row
        .prices()
        .flat()
        .get(&Price::online(Meter::TEXT_INPUT, When::default()));
    Some(rate.map_or(Usd::ZERO, |rate| {
        rate * Quantity::Count(query.usage.prompt_tokens)
    }))
}

/// `is_azure_model_router`
pub(super) fn is_model_router(model: &str) -> bool {
    let model = model.to_lowercase();
    model.contains("model-router")
        || model.contains("model_router")
        || model == "azure-model-router"
}

/// `_per_second_pricing_cost`: a row without a positive token price or tiers, in a wall-clock mode, with a
/// per-second price bills response time, not tokens
/// `chat/providers/vertex_ai.py` `cost_per_character`: a model `cost_router` does not price by token bills each
/// side by its character count when the row lists a character price, and by tokens otherwise. Past 128k tokens,
/// counted as four characters each, only the `_above_128k_tokens` character price bills, and it bills the
/// completion by its token count. `_handle_128k_pricing`: a row with an `_above_128k_tokens` token price bills
/// each side's reported token count at one rate, with no cache, modality, or service tier price
pub(super) fn vertex_characters(
    candidate: &Candidate,
    row: &impl LoweredRow,
    call: &CallContext,
    usage: &TokenUsage,
    (prompt, completion): (Usd, Usd),
) -> (Usd, Usd) {
    let model = &*candidate.model;
    let Some(counted) = usage.vertex_characters else {
        return (prompt, completion);
    };
    if candidate.provider != Provider::VertexAi {
        return (prompt, completion);
    }
    let uplift = call
        .non_global_endpoint
        .then(|| row.adjustments().get(&Uplift::NonGlobalEndpoint))
        .flatten();
    let flat = row.prices().flat();
    let (prompt, completion) = if prices_above_128k(row) {
        let by_token = |meter: Meter, tokens: u64| {
            let rate = |band: Band| {
                let when = When {
                    band,
                    ..Default::default()
                };
                flat.get(&Price::online(meter.clone(), when))
            };
            let rate = (tokens > 128_000)
                .then(|| rate(OVER_128K))
                .flatten()
                .or_else(|| rate(Band::Base));
            let cost = rate.map_or(Usd::ZERO, |rate| rate * Quantity::Count(tokens));
            uplift.map_or(cost, |uplift| cost * uplift)
        };
        (
            by_token(Meter::TEXT_INPUT, usage.prompt_tokens),
            by_token(Meter::TEXT_OUTPUT, counted.completion_tokens),
        )
    } else {
        (prompt, completion)
    };
    if !counted.any_model && VERTEX_TOKEN_PRICED.iter().any(|name| model.contains(name)) {
        return (prompt, completion);
    }
    let side = |characters: Option<f64>, meter: Meter, above_128k: f64, by_token: Usd| {
        let Some(characters) = characters else {
            return by_token;
        };
        let above = characters * 4.0 > 128_000.0 && !VERTEX_WITHOUT_128K_PRICING.contains(&model);
        let band = if above {
            Band::over_prompt_tokens(128_000)
        } else {
            Band::Base
        };
        let when = When {
            band,
            ..Default::default()
        };
        let Some(rate) = flat.get(&Price::online(meter, when)) else {
            return by_token;
        };
        let billed = if above { above_128k } else { characters };
        if !billed.is_finite() || billed < 0.0 {
            return Usd::ZERO;
        }
        let cost = rate * Quantity::Fraction(billed);
        uplift.map_or(cost, |uplift| cost * uplift)
    };
    let completion_tokens = counted.completion_tokens as f64;
    (
        side(
            counted.prompt,
            Meter::Input(InputUnit::Character),
            counted.prompt.unwrap_or_default(),
            prompt,
        ),
        side(
            counted.completion,
            Meter::Output(OutputUnit::Character),
            completion_tokens,
            completion,
        ),
    )
}

/// `cost_per_generated_song`: Lyria bills a flat price per song, which its row lists as `output_cost_per_image`
pub(super) fn song_fee(candidate: &Candidate, row: &impl LoweredRow, usage: &TokenUsage) -> Usd {
    let gemini = matches!(&candidate.provider, Provider::Other(name) if name == "gemini");
    if !gemini || !row.facts().bills_each_song {
        return Usd::ZERO;
    }
    let meter = Meter::Output(OutputUnit::Image(None));
    row.prices()
        .flat()
        .get(&crate::price::Price::online(meter, Default::default()))
        .filter(|rate| rate.get() > 0.0)
        .map_or(Usd::ZERO, |rate| {
            rate * Quantity::Count(usage.generated_songs)
        })
}

fn bills_seconds(row: &impl LoweredRow) -> bool {
    let prices = row.prices();
    let flat = prices.flat();
    let positive = |meter: Meter| {
        flat.get(&crate::price::Price::online(meter, Default::default()))
            .is_some_and(|rate| rate.get() > 0.0)
    };
    let per_second = [
        Meter::WallClockSecond,
        Meter::Input(InputUnit::Second),
        Meter::Output(OutputUnit::Second(None)),
    ];
    !positive(Meter::TEXT_INPUT)
        && !positive(Meter::TEXT_OUTPUT)
        && prices.tiers().is_none()
        && flat.billing().wall_clock != WallClock::Never
        && per_second.into_iter().any(|meter| {
            flat.get(&crate::price::Price::online(meter, Default::default()))
                .is_some()
        })
}

/// Vertex's `_handle_128k_pricing` path, for rows with `_above_128k_tokens` token prices
fn prices_above_128k(row: &impl LoweredRow) -> bool {
    row.prices().flat().iter().any(|(price, _)| {
        (price.meter == Meter::TEXT_INPUT || price.meter == Meter::TEXT_OUTPUT)
            && price.channel == Channel::Online
            && price.when.tier == ServiceTier::Standard
            && price.when.band == OVER_128K
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::query::WebSearchUse;
    use crate::testing::{
        BASE, TestRow, call, candidate, over, prices, row_ref, text_row, tokens_query,
    };

    fn search(requests: u64, context: Option<SearchContextSize>) -> TokenUsage {
        TokenUsage {
            web_search: Some(WebSearchUse { requests, context }),
            ..TokenUsage::default()
        }
    }

    #[rstest]
    #[case::total_already_holds_the_reasoning(Some(150), 50)]
    #[case::total_leaves_the_reasoning_out(Some(170), 70)]
    #[case::no_total_reported(None, 50)]
    fn xai_adds_reasoning_the_completion_count_left_out(
        #[case] total_tokens: Option<u64>,
        #[case] billed_output: u64,
    ) {
        let usage = TokenUsage {
            prompt_tokens: 100,
            output: Modalities {
                text: 30,
                ..Modalities::default()
            },
            reasoning: 20,
            total_tokens,
            ..TokenUsage::default()
        };
        let billed = Rule::Xai.billed(&usage, &text_row(1.0, 1.0));
        assert_eq!((billed.output.text, billed.reasoning), (billed_output, 0));
    }

    #[rstest]
    #[case::anthropic_medium_per_request(
        Rule::Anthropic,
        search(3, Some(SearchContextSize::High)),
        6.0
    )]
    #[case::anthropic_zero_requests(Rule::Anthropic, search(0, None), 0.0)]
    #[case::bedrock_requested_size(Rule::Bedrock { geo: true }, search(3, Some(SearchContextSize::High)), 15.0)]
    #[case::bedrock_defaults_to_medium(Rule::Bedrock { geo: true }, search(3, None), 6.0)]
    #[case::bedrock_zero_requests(Rule::Bedrock { geo: false }, search(0, None), 0.0)]
    #[case::no_search(Rule::Anthropic, TokenUsage::default(), 0.0)]
    fn web_search_bills_by_provider(
        #[case] rule: Rule,
        #[case] usage: TokenUsage,
        #[case] expected: f64,
    ) {
        let prices = prices(&[
            (
                Meter::WebSearch(SearchContextSize::Medium),
                ServiceTier::Standard,
                BASE,
                2.0,
            ),
            (
                Meter::WebSearch(SearchContextSize::High),
                ServiceTier::Standard,
                BASE,
                5.0,
            ),
        ]);
        let quote = prices.quote(&call(), 0);
        assert_eq!(
            rule.web_search_fee(&quote, &usage).map(Usd::get),
            Ok(expected)
        );
    }

    #[rstest]
    fn a_search_price_main_would_read_off_the_served_model_is_left_to_python() {
        let prices = prices(&[(Meter::TEXT_INPUT, ServiceTier::Standard, BASE, 1.0)]);
        let quote = prices.quote(&call(), 0);
        assert_eq!(
            Rule::Anthropic.web_search_fee(&quote, &search(1, None)),
            Err(Kind::Tokens)
        );
        assert_eq!(
            Rule::Bedrock { geo: true }
                .web_search_fee(&quote, &search(1, None))
                .map(Usd::get),
            Ok(0.0)
        );
    }

    #[rstest]
    #[case::global("global", None)]
    #[case::not_available("not_available", None)]
    #[case::upper("US", Some("us"))]
    fn a_global_geo_bills_no_geo_uplift(#[case] geo: &str, #[case] expected: Option<&str>) {
        let usage = TokenUsage {
            inference_geo: Some(InferenceGeo::new(geo)),
            ..TokenUsage::default()
        };
        assert_eq!(
            billed_geo(&usage).as_ref().map(InferenceGeo::as_str),
            expected
        );
    }

    #[rstest]
    #[case::router("azure_ai/model-router")]
    #[case::underscore("Model_Router/gpt-5")]
    #[case::named("azure-model-router")]
    fn model_router_names_are_detected(#[case] model: &str) {
        assert!(is_model_router(model));
    }

    fn rule_for(
        provider: Provider,
        model: &str,
        row: &TestRow,
        usage: TokenUsage,
    ) -> Result<Rule, Kind> {
        let query = tokens_query(provider.clone(), model, usage);
        Rule::new(
            &candidate(provider, model),
            &row_ref(model),
            row,
            Lookup::Catalog,
            &query,
        )
    }

    #[rstest]
    #[case::deepseek("deepseek", TokenUsage::default(), Ok(Rule::GenericStandardTier))]
    #[case::tencent("tencent", TokenUsage::default(), Ok(Rule::GenericStandardTier))]
    #[case::amazon_nova("amazon_nova", TokenUsage::default(), Ok(Rule::Generic))]
    #[case::databricks("databricks", TokenUsage::default(), Ok(Rule::Generic))]
    #[case::web_search_is_priced_elsewhere("deepseek", search(1, None), Err(Kind::Tokens))]
    #[case::dashscope("dashscope", TokenUsage::default(), Ok(Rule::Dashscope))]
    #[case::qwencloud("qwencloud", TokenUsage::default(), Ok(Rule::Dashscope))]
    #[case::qwen_ai_platform("qwen_ai_platform", TokenUsage::default(), Ok(Rule::Dashscope))]
    #[case::groq("groq", TokenUsage::default(), Ok(Rule::GenericWithResidency))]
    #[case::gemini("gemini", TokenUsage::default(), Ok(Rule::Generic))]
    #[case::lemonade("lemonade", TokenUsage::default(), Ok(Rule::Lemonade))]
    #[case::xai("xai", TokenUsage::default(), Ok(Rule::Xai))]
    #[case::xai_web_search_is_priced_elsewhere("xai", search(1, None), Err(Kind::Tokens))]
    #[case::openai("openai", TokenUsage::default(), Ok(Rule::GenericWithResidency))]
    #[case::together_ai("together_ai", TokenUsage::default(), Ok(Rule::GenericWithResidency))]
    #[case::fireworks_ai("fireworks_ai", TokenUsage::default(), Ok(Rule::GenericStandardTier))]
    #[case::openai_web_search_is_priced_elsewhere("openai", search(1, None), Err(Kind::Tokens))]
    #[case::azure("azure", TokenUsage::default(), Ok(Rule::Generic))]
    #[case::azure_web_search_is_priced_elsewhere("azure", search(1, None), Err(Kind::Tokens))]
    #[case::perplexity("perplexity", TokenUsage::default(), Ok(Rule::Perplexity))]
    #[case::perplexity_web_search("perplexity", search(1, None), Ok(Rule::Perplexity))]
    #[case::a_provider_without_a_rule_of_its_own(
        "replicate",
        TokenUsage::default(),
        Ok(Rule::GenericWithResidency)
    )]
    #[case::its_web_search_is_priced_elsewhere("replicate", search(1, None), Err(Kind::Tokens))]
    fn a_provider_priced_by_the_row_alone(
        #[case] provider: &str,
        #[case] usage: TokenUsage,
        #[case] expected: Result<Rule, Kind>,
    ) {
        assert_eq!(
            rule_for(
                Provider::Other(provider.into()),
                "model",
                &text_row(1.0, 1.0),
                usage
            ),
            expected
        );
    }

    #[rstest]
    #[case::vertex_claude(
        Provider::VertexAi,
        "claude-opus-4-8",
        text_row(1.0, 1.0),
        Ok(Rule::Vertex)
    )]
    #[case::vertex_gemini_2(
        Provider::VertexAi,
        "gemini-2.5-pro",
        text_row(1.0, 1.0),
        Ok(Rule::Vertex)
    )]
    #[case::vertex_128k_pricing(
        Provider::VertexAi,
        "claude-opus-4-8",
        TestRow {
            prices: prices(&[(Meter::TEXT_OUTPUT, ServiceTier::Standard, over(128_000), 1.0)]),
            ..text_row(1.0, 1.0)
        },
        Err(Kind::Tokens)
    )]
    #[case::vertex_other_band(
        Provider::VertexAi,
        "claude-opus-4-8",
        TestRow {
            prices: prices(&[(Meter::TEXT_OUTPUT, ServiceTier::Standard, over(200_000), 1.0)]),
            ..text_row(1.0, 1.0)
        },
        Ok(Rule::Vertex)
    )]
    #[case::per_second_row(
        Provider::Anthropic,
        "claude",
        TestRow {
            prices: prices(&[(Meter::WallClockSecond, ServiceTier::Standard, BASE, 1.0)]),
            ..TestRow::default()
        },
        Err(Kind::Tokens)
    )]
    #[case::per_second_beside_token_prices(
        Provider::Anthropic,
        "claude",
        TestRow {
            prices: prices(&[
                (Meter::WallClockSecond, ServiceTier::Standard, BASE, 1.0),
                (Meter::TEXT_INPUT, ServiceTier::Standard, BASE, 1.0),
            ]),
            ..TestRow::default()
        },
        Ok(Rule::Anthropic)
    )]
    fn a_row_main_prices_another_way_is_left_to_python(
        #[case] provider: Provider,
        #[case] model: &str,
        #[case] row: TestRow,
        #[case] expected: Result<Rule, Kind>,
    ) {
        assert_eq!(
            rule_for(provider, model, &row, TokenUsage::default()),
            expected
        );
    }

    #[rstest]
    #[case::claude("claude-opus-4-8", Ok(Rule::Vertex))]
    #[case::gemini("gemini-2.5-pro", Err(Kind::Tokens))]
    fn vertex_web_search_is_ported_for_claude_only(
        #[case] model: &str,
        #[case] expected: Result<Rule, Kind>,
    ) {
        let row = text_row(1.0, 1.0);
        assert_eq!(
            rule_for(Provider::VertexAi, model, &row, search(1, None)),
            expected
        );
    }

    #[rstest]
    fn an_azure_ai_call_the_client_sent_to_the_model_router_is_left_to_python() {
        let row = text_row(1.0, 1.0);
        let query = TokensQuery {
            requested_model: Some("azure_ai/model-router".into()),
            model_router_fee: None,
            ..tokens_query(Provider::AzureAi, "gpt-5", TokenUsage::default())
        };
        let rule = Rule::new(
            &candidate(Provider::AzureAi, "gpt-5"),
            &row_ref("gpt-5"),
            &row,
            Lookup::Catalog,
            &query,
        );
        assert_eq!(rule, Err(Kind::Tokens));
    }
}
