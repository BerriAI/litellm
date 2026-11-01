use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::sync::OnceLock;

use litellm_domain::cost::apply::{CostBreakdown, CostError, CostLine, PricingContext, apply};
use litellm_domain::cost::lower::{LoweredEntry, lower_entry};
use litellm_domain::cost::meter::*;
use litellm_domain::cost::price::{Adjustments, Billing, Price, Prices, When};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::CatalogVersionId;
use litellm_domain::money::{Money, MoneyError, Quantity, UnitPrice};
use litellm_domain::usage::normalize::{AnthropicUsage, DeepSeekUsage, UsageError};
use litellm_domain::usage::{
    GuardrailUnitName, ImageQuality, ImageSize, RegionClass, SearchTier, ServerToolKind,
    ServiceTier, ServiceUnit, StorageKind, Usage, VideoResolution,
};
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Map, Value, json};

pub(crate) const AT_PEAK: &str = "2026-11-02T02:00:00Z";
const AT_OFF_PEAK: &str = "2026-11-02T05:00:00Z";

const TEXT_IN: Meter = Meter::TEXT_INPUT;
const TEXT_OUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Text));
const CACHE_READ: Meter = Meter::CacheRead {
    kind: TokenKind::Text,
    mode: CacheReadMode::Implicit,
};

fn catalog() -> &'static Map<String, Value> {
    static CATALOG: OnceLock<Value> = OnceLock::new();
    CATALOG
        .get_or_init(|| litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap())
        .as_object()
        .unwrap()
}

pub(crate) fn entry(name: &str) -> LoweredEntry {
    lower_entry(catalog()[name].as_object().unwrap()).unwrap()
}

/// A real catalog row with one field replaced.
pub(crate) fn entry_with(name: &str, field: &str, value: Value) -> LoweredEntry {
    let mut row = catalog()[name].as_object().unwrap().clone();
    row.insert(field.to_owned(), value);
    lower_entry(&row).unwrap()
}

pub(crate) fn dec(text: &str) -> Decimal {
    Decimal::from_str_exact(text).unwrap()
}

pub(crate) fn money(text: &str) -> Money {
    Money::new(dec(text))
}

fn version() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::from_str("01JBQ3Z5X7M8N9P0Q1R2S3T4V5").unwrap(),
        overrides: OverridesRevision(7),
    }
}

pub(crate) fn ctx(at: &str) -> PricingContext {
    PricingContext {
        at: at.parse().unwrap(),
        explicit_cache: false,
        price_version: version(),
    }
}

pub(crate) fn cost(name: &str, usage: &Usage, ctx: &PricingContext) -> CostBreakdown {
    let lowered = entry(name);
    apply(&lowered.prices, &lowered.adjustments, usage, ctx).unwrap()
}

fn total(name: &str, usage: &Usage) -> Money {
    let breakdown = cost(name, usage, &ctx(AT_PEAK));
    assert!(
        breakdown.is_complete(),
        "{name}: {:?}",
        breakdown.price_missing
    );
    breakdown.total
}

fn service(unit: ServiceUnit, quantity: &str) -> Usage {
    Usage {
        requests: 1,
        service: BTreeMap::from([(unit, Quantity::new(dec(quantity)).unwrap())]),
        ..Usage::default()
    }
}

fn tools(kind: ServerToolKind, calls: u64) -> Usage {
    Usage {
        requests: 1,
        server_tool_calls: BTreeMap::from([(kind, calls)]),
        ..Usage::default()
    }
}

fn missing(meters: &[Meter]) -> BTreeSet<Meter> {
    meters.iter().cloned().collect()
}

// ---------------------------------------------------------------- golden amounts

#[derive(Deserialize)]
struct Golden {
    name: String,
    model: String,
    usage_fixture: String,
    report: String,
    at: String,
    total: String,
}

fn normalized(report: &str, fixture: &str) -> Usage {
    let usage = litellm_test_suite::read_json(&litellm_test_suite::fixture_path(fixture)).unwrap()
        ["usage"]
        .clone();
    match report {
        "anthropic" => AnthropicUsage::deserialize(usage).unwrap().normalize(),
        "deepseek" => DeepSeekUsage::deserialize(usage).unwrap().normalize(),
        other => panic!("unknown report {other}"),
    }
    .unwrap()
}

#[test]
fn golden_costs_match_exactly() {
    let goldens: Vec<Golden> = serde_json::from_value(
        litellm_test_suite::read_json(&litellm_test_suite::fixture_path("cost/golden_costs.json"))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(goldens.len(), 6);
    for golden in goldens {
        let usage = normalized(&golden.report, &golden.usage_fixture);
        let breakdown = cost(&golden.model, &usage, &ctx(&golden.at));
        assert_eq!(breakdown.total, money(&golden.total), "{}", golden.name);
        assert!(breakdown.is_complete(), "{}", golden.name);
        assert!(breakdown.price_tier_fallback.is_empty(), "{}", golden.name);
        assert_eq!(breakdown.price_version, version(), "{}", golden.name);
    }
}

#[test]
fn lines_carry_meter_quantity_rate_and_amount() {
    let usage = normalized("anthropic", "usage/anthropic_cache_write_1h.json");
    let breakdown = cost("claude-haiku-4-5", &usage, &ctx(AT_PEAK));
    let line = |meter: Meter, quantity: u64, rate: &str, amount: &str| CostLine {
        meter,
        quantity: Quantity::from_u64(quantity),
        unit_price: UnitPrice::new(dec(rate)).unwrap(),
        amount: money(amount),
    };
    assert_eq!(
        breakdown.lines,
        vec![
            line(TEXT_IN, 512, "0.000001", "0.000512"),
            line(
                Meter::CacheWrite {
                    kind: TokenKind::Text,
                    ttl: CacheTtl::Default
                },
                2048,
                "0.00000125",
                "0.00256"
            ),
            line(
                Meter::CacheWrite {
                    kind: TokenKind::Text,
                    ttl: CacheTtl::OneHour
                },
                7168,
                "0.000002",
                "0.014336"
            ),
            line(TEXT_OUT, 350, "0.000005", "0.00175"),
        ]
    );
    let sum = breakdown
        .lines
        .iter()
        .try_fold(Money::ZERO, |acc, line| acc.checked_add(line.amount))
        .unwrap();
    assert_eq!(sum, breakdown.total);
}

// ---------------------------------------------------------------- brief cases

#[test]
fn missing_price_is_flagged_not_zero() {
    let mut u = Usage {
        input_uncached: 10,
        audio_out: 5,
        requests: 1,
        ..Default::default()
    };
    let b = cost("claude-haiku-4-5", &u, &ctx(AT_PEAK));
    assert_eq!(
        b.price_missing,
        missing(&[Meter::Output(OutputUnit::Token(TokenKind::Audio))])
    );
    assert!(!b.is_complete());
    assert_eq!(b.total, money("0.00001"));
    assert_eq!(b.lines.len(), 1);
    u.audio_out = 0;
    assert!(cost("claude-haiku-4-5", &u, &ctx(AT_PEAK)).is_complete());
}

#[test]
fn reasoning_without_price_bills_at_output_rate() {
    let u = Usage {
        output_reasoning: 100,
        requests: 1,
        ..Default::default()
    };
    assert_eq!(total("claude-haiku-4-5", &u), money("0.0005"));
    // vertex_ai/gemini-3.5-flash has its own reasoning price (9E-6).
    assert_eq!(total("vertex_ai/gemini-3.5-flash", &u), money("0.0009"));
}

#[test]
fn tiered_pricing_uses_prompt_band() {
    let small = Usage {
        input_uncached: 1_000,
        requests: 1,
        ..Default::default()
    };
    let large = Usage {
        input_uncached: 300_000,
        requests: 1,
        ..Default::default()
    };
    assert_eq!(total("dashscope/qwen-flash", &small), money("0.00005"));
    assert_eq!(total("dashscope/qwen-flash", &large), money("0.075"));
    // The band is the whole prompt's: cached tokens count toward it.
    let mixed = Usage {
        input_uncached: 200_000,
        cache_read: 100_000,
        output_text: 10,
        requests: 1,
        ..Default::default()
    };
    // 200000 × 2.5E-7 + 100000 × 2.5E-7 (cache read borrows the banded input) + 10 × 2E-6
    assert_eq!(total("dashscope/qwen-flash", &mixed), money("0.07502"));
}

// ---------------------------------------------------------------- channels, tiers, off-peak

#[test]
fn batch_channel_uses_batch_prices_and_records_online_fallback() {
    let usage = Usage {
        input_uncached: 1_000,
        output_text: 100,
        requests: 1,
        service_tier: ServiceTier::Batch,
        ..Default::default()
    };
    let haiku = cost("claude-haiku-4-5", &usage, &ctx(AT_PEAK));
    assert_eq!(haiku.total, money("0.00075"));
    assert!(haiku.price_tier_fallback.is_empty());

    // deepseek-flash has no batch prices: online prices, recorded as a tier fallback.
    let deepseek = cost("deepseek-flash", &usage, &ctx(AT_PEAK));
    assert_eq!(deepseek.total, money("0.00042"));
    assert_eq!(deepseek.price_tier_fallback, missing(&[TEXT_IN, TEXT_OUT]));
    assert!(deepseek.is_complete());

    // Off-peak overlays the online rates the batch request fell back to.
    let off_peak = cost("deepseek-flash", &usage, &ctx(AT_OFF_PEAK));
    assert_eq!(off_peak.total, money("0.00021"));
    assert_eq!(off_peak.price_tier_fallback, missing(&[TEXT_IN, TEXT_OUT]));
}

#[test]
fn rate_tier_without_price_bills_standard_and_is_not_a_channel_fallback() {
    let usage = Usage {
        input_uncached: 1_000,
        requests: 1,
        service_tier: ServiceTier::Priority,
        ..Default::default()
    };
    let haiku = cost("claude-haiku-4-5", &usage, &ctx(AT_PEAK));
    assert_eq!(haiku.total, money("0.001"));
    assert!(haiku.price_tier_fallback.is_empty());
    assert_eq!(total("vertex_ai/gemini-3.5-flash", &usage), money("0.0027"));
}

#[test]
fn off_peak_replaces_rates_and_reasoning_borrows_the_off_peak_output_rate() {
    let usage = Usage {
        input_uncached: 1_000,
        cache_read: 1_000,
        output_text: 100,
        output_reasoning: 100,
        requests: 1,
        ..Default::default()
    };
    // Peak: 1000 × 3E-7 + 1000 × 6E-9 + 200 × 1.2E-6
    assert_eq!(
        cost("deepseek-flash", &usage, &ctx(AT_PEAK)).total,
        money("0.000546")
    );
    // Off-peak: 1000 × 1.5E-7 + 1000 × 3E-9 + 200 × 6E-7 (Python apply_off_peak_pricing:
    // reasoning without a dedicated rate bills the off-peak output rate).
    let off_peak = cost("deepseek-flash", &usage, &ctx(AT_OFF_PEAK));
    assert_eq!(off_peak.total, money("0.000273"));
    let reasoning = off_peak
        .lines
        .iter()
        .find(|line| line.meter == Meter::Output(OutputUnit::ReasoningToken))
        .unwrap();
    assert_eq!(
        reasoning.unit_price,
        UnitPrice::new(dec("0.0000006")).unwrap()
    );
}

#[test]
fn explicit_cache_reads_bill_the_explicit_rate_or_the_cache_read_rate() {
    let usage = Usage {
        cache_read: 1_000,
        requests: 1,
        ..Default::default()
    };
    let explicit = PricingContext {
        explicit_cache: true,
        ..ctx(AT_PEAK)
    };
    let qwen = cost("dashscope/qwen3.7-max", &usage, &explicit);
    assert_eq!(qwen.total, money("0.00025"));
    assert_eq!(
        qwen.lines[0].meter,
        Meter::CacheRead {
            kind: TokenKind::Text,
            mode: CacheReadMode::Explicit
        }
    );
    assert_eq!(total("dashscope/qwen3.7-max", &usage), money("0.0005"));
    // No explicit price: the regular cache-read rate (Python utils.py:1568-1570).
    assert_eq!(
        cost("claude-haiku-4-5", &usage, &explicit).total,
        money("0.0001")
    );
}

// ---------------------------------------------------------------- uplift

#[test]
fn region_uplift_multiplies_every_line() {
    let usage = |region| Usage {
        input_uncached: 1_000,
        output_text: 10,
        requests: 1,
        region_class: region,
        ..Default::default()
    };
    // gpt-6-astra: 1000 × 1E-5 + 10 × 5E-5 = 0.0105; residency uplift 1.1 on eu and us.
    assert_eq!(total("gpt-6-astra", &usage(None)), money("0.0105"));
    assert_eq!(
        total("gpt-6-astra", &usage(Some(RegionClass::Eu))),
        money("0.01155")
    );
    assert_eq!(
        total("gpt-6-astra", &usage(Some(RegionClass::Us))),
        money("0.01155")
    );
    // No non-global-endpoint multiplier on this row.
    assert_eq!(
        total("gpt-6-astra", &usage(Some(RegionClass::Regional))),
        money("0.0105")
    );
    // vertex_ai/gemini-3.5-flash: 1000 × 1.5E-6 + 10 × 9E-6 = 0.00159; endpoint uplift 1.1.
    let vertex = cost(
        "vertex_ai/gemini-3.5-flash",
        &usage(Some(RegionClass::Regional)),
        &ctx(AT_PEAK),
    );
    assert_eq!(vertex.total, money("0.001749"));
    assert_eq!(
        vertex.lines[0].unit_price,
        UnitPrice::new(dec("0.00000165")).unwrap()
    );
    assert_eq!(vertex.lines[0].amount, money("0.00165"));
    assert_eq!(
        total("vertex_ai/gemini-3.5-flash", &usage(Some(RegionClass::Eu))),
        money("0.00159")
    );
}

// ---------------------------------------------------------------- server tools and requests

#[test]
fn web_search_bills_per_query_unless_gemini_bills_per_prompt() {
    let medium = ServerToolKind::WebSearch {
        tier: SearchTier::Medium,
    };
    let low = ServerToolKind::WebSearch {
        tier: SearchTier::Low,
    };
    // No billing unit on an OpenAI row: every reported search bills
    // (Python tool_call_cost_tracking.py:221-242).
    let openai = cost("gpt-4o-search-preview", &tools(medium, 3), &ctx(AT_PEAK));
    assert_eq!(openai.total, money("0.075"));
    assert_eq!(openai.lines[0].quantity, Quantity::from_u64(3));
    // Anthropic: searches × search_context medium (Python anthropic/cost_calculation.py:115-125).
    assert_eq!(total("claude-sonnet-4-5", &tools(medium, 3)), money("0.03"));
    // Claude on Vertex AI routes to the Anthropic calculator: per query.
    assert_eq!(
        total("vertex_ai/claude-haiku-4-5", &tools(medium, 3)),
        money("0.03")
    );
    // Gemini rows without a billing unit bill once per grounded prompt
    // (Python gemini/cost_calculator.py:65-69), on the Gemini API and on Vertex AI.
    let gemini = cost("gemini/gemini-2.5-flash", &tools(medium, 3), &ctx(AT_PEAK));
    assert_eq!(gemini.total, money("0.035"));
    assert_eq!(gemini.lines[0].quantity, Quantity::from_u64(1));
    assert_eq!(total("gemini-2.5-flash", &tools(medium, 3)), money("0.035"));
    assert_eq!(
        total("gemini-2.5-flash", &tools(ServerToolKind::GoogleMaps, 2)),
        money("0.025")
    );
    // Gemini rows that say per_query bill each query.
    assert_eq!(
        total("gemini-3.1-flash-lite", &tools(low, 3)),
        money("0.042")
    );
    assert_eq!(
        total(
            "gemini-3.1-flash-lite",
            &tools(ServerToolKind::GoogleMaps, 2)
        ),
        money("0.028")
    );
    // A row with no web-search price leaves the calls unpriced.
    assert_eq!(
        cost("claude-haiku-4-5", &tools(medium, 1), &ctx(AT_PEAK)).price_missing,
        missing(&[Meter::WebSearch(SearchTier::Medium)])
    );
}

#[test]
fn provisioned_seconds_bill_the_commitment_rate() {
    // cost_per_second and input_cost_per_second are both 0.001902 on this row.
    assert_eq!(
        total(
            "bedrock/*/1-month-commitment/cohere.command-light-text-v14",
            &service(ServiceUnit::ProvisionedSeconds, "10")
        ),
        money("0.01902")
    );
}

#[test]
fn request_price_is_a_surcharge_billed_only_when_the_row_has_one() {
    let usage = Usage {
        output_text: 100,
        requests: 1,
        ..Default::default()
    };
    // perplexity/pplx-70b-online: 0.005 per request + 100 × 2.8E-6.
    let pplx = cost("perplexity/pplx-70b-online", &usage, &ctx(AT_PEAK));
    assert_eq!(pplx.total, money("0.00528"));
    assert!(pplx.is_complete());
    assert!(
        pplx.lines
            .iter()
            .any(|line| line.meter == Meter::Input(InputUnit::Request))
    );
    let haiku = cost("claude-haiku-4-5", &usage, &ctx(AT_PEAK));
    assert_eq!(haiku.total, money("0.0005"));
    assert!(haiku.is_complete());
    assert_eq!(haiku.lines.len(), 1);
}

// ---------------------------------------------------------------- service units

#[test]
fn service_units_bill_their_catalog_meter() {
    let size = |label: &str| ServiceUnit::ImageCount {
        size: ImageSize::new(label),
        quality: ImageQuality::new("standard"),
    };
    // whisper-1 prices audio seconds as input_cost_per_second (transcription mode).
    assert_eq!(
        total("whisper-1", &service(ServiceUnit::AudioInSeconds, "30")),
        money("0.003")
    );
    assert_eq!(
        total(
            "amazon.nova-2-multimodal-embeddings-v1:0",
            &service(ServiceUnit::AudioInSeconds, "10")
        ),
        money("0.0014")
    );
    assert_eq!(
        total("whisper-1", &service(ServiceUnit::AudioOutSeconds, "2.5")),
        money("0.00025")
    );
    assert_eq!(
        total(
            "openai/sora-2",
            &service(
                ServiceUnit::VideoOutSeconds {
                    resolution: VideoResolution::new("720p")
                },
                "4"
            )
        ),
        money("0.4")
    );
    // A size with no sized price bills the flat image price (Python fal_ai cost_calculator.py:159-163).
    assert_eq!(
        total("gemini-2.5-flash-image", &service(size("1K"), "2")),
        money("0.078")
    );
    assert_eq!(
        total(
            "azure_ai/mistral-ocr-4-0",
            &service(ServiceUnit::OcrAnnotationPages, "10")
        ),
        money("0.05")
    );
    // Annotation without its own price bills the page price (spec §6.4, cost_calculator.py:2628-2629).
    assert_eq!(
        total(
            "azure_ai/mistral-document-ai-2512",
            &service(ServiceUnit::OcrAnnotationPages, "10")
        ),
        money("0.03")
    );
    assert_eq!(
        total(
            "azure_ai/mistral-document-ai-2512",
            &service(ServiceUnit::OcrPages, "10")
        ),
        money("0.03")
    );
    assert_eq!(
        total(
            "amazon.nova-2-multimodal-embeddings-v1:0",
            &service(ServiceUnit::VideoInSeconds, "10")
        ),
        money("0.007")
    );
}

#[test]
fn rerank_queries_and_search_units_bill_the_query_price() {
    assert_eq!(
        total(
            "amazon.rerank-v1:0",
            &service(ServiceUnit::RerankQueries, "3")
        ),
        money("0.003")
    );
    // Cohere bills `billed_units.search_units` at the query price.
    assert_eq!(
        total("rerank-v3.5", &service(ServiceUnit::RerankSearchUnits, "2")),
        money("0.004")
    );
}

#[test]
fn override_only_units_are_missing_without_an_override() {
    for (unit, meter) in [
        (
            ServiceUnit::TrainingTokens,
            Meter::Feature(Feature::TrainingToken),
        ),
        (
            ServiceUnit::SandboxSeconds,
            Meter::Feature(Feature::SandboxSecond),
        ),
        (
            ServiceUnit::SandboxSessions,
            Meter::Feature(Feature::SandboxSession),
        ),
        (
            ServiceUnit::StorageGbDays {
                kind: StorageKind::Container,
            },
            Meter::Storage(StorageKind::Container),
        ),
    ] {
        let b = cost("gpt-6-astra", &service(unit, "1"), &ctx(AT_PEAK));
        assert_eq!(b.price_missing, missing(&[meter]));
        assert_eq!(b.total, Money::ZERO);
    }
}

#[test]
fn quantity_bands_usage_does_not_carry_are_missing_not_base_priced() {
    // multimodalembedding prices video seconds by the requested embedding interval
    // (`_above_8s_interval`, `_above_15s_interval`), which usage does not carry.
    let video = cost(
        "multimodalembedding",
        &service(ServiceUnit::VideoInSeconds, "10"),
        &ctx(AT_PEAK),
    );
    assert_eq!(
        video.price_missing,
        missing(&[Meter::Input(InputUnit::VideoSecond { over_seconds: None })])
    );
    // exa_ai/search prices a query by its max_results tier, which usage does not carry.
    let search = cost(
        "exa_ai/search",
        &service(ServiceUnit::SearchQueries { tier: None }, "1"),
        &ctx(AT_PEAK),
    );
    assert_eq!(
        search.price_missing,
        missing(&[Meter::Input(InputUnit::Query { over_results: None })])
    );
    assert_eq!(search.total, Money::ZERO);
}

#[test]
fn apply_maps_every_usage_field_to_one_line_in_table_order() {
    let q = |text: &str| Quantity::new(dec(text)).unwrap();
    let usage = Usage {
        input_uncached: 1,
        cache_read: 2,
        cache_write_5m: 3,
        cache_write_1h: 4,
        cache_write_12h: 5,
        output_text: 6,
        output_reasoning: 7,
        audio_in: 8,
        audio_out: 9,
        image_in: 10,
        image_out: 11,
        video_in: 12,
        cache_read_audio: 13,
        cache_read_image: 14,
        citation: 15,
        server_tool_calls: BTreeMap::from([
            (
                ServerToolKind::WebSearch {
                    tier: SearchTier::High,
                },
                16,
            ),
            (ServerToolKind::GoogleMaps, 17),
        ]),
        requests: 18,
        service: BTreeMap::from([
            (
                ServiceUnit::ImageCount {
                    size: ImageSize::new("1024"),
                    quality: ImageQuality::new("hd"),
                },
                q("19"),
            ),
            (ServiceUnit::ImagePixels, q("20")),
            (ServiceUnit::AudioInSeconds, q("21.5")),
            (ServiceUnit::AudioOutSeconds, q("22")),
            (ServiceUnit::TtsCharacters, q("23")),
            (
                ServiceUnit::VideoOutSeconds {
                    resolution: VideoResolution::new("4k"),
                },
                q("24"),
            ),
            (ServiceUnit::VideoInSeconds, q("25")),
            (ServiceUnit::OcrPages, q("26")),
            (ServiceUnit::OcrAnnotationPages, q("27")),
            (ServiceUnit::OcrCredits, q("28")),
            (ServiceUnit::SearchQueries { tier: None }, q("29")),
            (
                ServiceUnit::SearchQueries {
                    tier: Some(SearchTier::Low),
                },
                q("30"),
            ),
            (ServiceUnit::RerankQueries, q("31")),
            (ServiceUnit::RerankSearchUnits, q("32")),
            (
                ServiceUnit::StorageGbDays {
                    kind: StorageKind::VectorStore,
                },
                q("33"),
            ),
            (ServiceUnit::CodeInterpreterSessions, q("34")),
            (ServiceUnit::FileSearchCalls, q("35")),
            (ServiceUnit::ComputerUseTokensIn, q("36")),
            (ServiceUnit::ComputerUseTokensOut, q("37")),
            (ServiceUnit::TrainingTokens, q("38")),
            (
                ServiceUnit::GuardrailUnits {
                    unit: GuardrailUnitName::new("contentPolicyUnits"),
                },
                q("39"),
            ),
            (ServiceUnit::TextMessages, q("40")),
            (ServiceUnit::SandboxSeconds, q("41")),
            (ServiceUnit::SandboxSessions, q("42")),
            (ServiceUnit::ProvisionedSeconds, q("43")),
            (ServiceUnit::DbuTokensIn, q("44")),
            (ServiceUnit::DbuTokensOut, q("45")),
        ]),
        ..Usage::default()
    };
    let n = |count: u64| Quantity::from_u64(count);
    let expected = vec![
        (TEXT_IN, n(1)),
        (CACHE_READ, n(2)),
        (
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::Default,
            },
            n(3),
        ),
        (
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::OneHour,
            },
            n(4),
        ),
        (
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::TwelveHours,
            },
            n(5),
        ),
        (TEXT_OUT, n(6)),
        (Meter::Output(OutputUnit::ReasoningToken), n(7)),
        (Meter::Input(InputUnit::Token(TokenKind::Audio)), n(8)),
        (Meter::Output(OutputUnit::Token(TokenKind::Audio)), n(9)),
        (Meter::Input(InputUnit::Token(TokenKind::Image)), n(10)),
        (Meter::Output(OutputUnit::Token(TokenKind::Image)), n(11)),
        (Meter::Input(InputUnit::Token(TokenKind::Video)), n(12)),
        (
            Meter::CacheRead {
                kind: TokenKind::Audio,
                mode: CacheReadMode::Implicit,
            },
            n(13),
        ),
        (
            Meter::CacheRead {
                kind: TokenKind::Image,
                mode: CacheReadMode::Implicit,
            },
            n(14),
        ),
        (Meter::Feature(Feature::CitationToken), n(15)),
        (Meter::WebSearch(SearchTier::High), n(16)),
        (Meter::Feature(Feature::GoogleMapsGroundingQuery), n(17)),
        (Meter::Input(InputUnit::Request), n(18)),
        (
            Meter::Output(OutputUnit::Image(Some(ImageSize::new("1024")))),
            q("19"),
        ),
        (Meter::Input(InputUnit::Pixel), q("20")),
        (Meter::Input(InputUnit::AudioSecond), q("21.5")),
        (Meter::Output(OutputUnit::AudioSecond), q("22")),
        (Meter::Input(InputUnit::Character), q("23")),
        (
            Meter::Output(OutputUnit::VideoSecond(Some(VideoResolution::new("4k")))),
            q("24"),
        ),
        (
            Meter::Input(InputUnit::VideoSecond { over_seconds: None }),
            q("25"),
        ),
        (Meter::Feature(Feature::OcrPage), q("26")),
        (Meter::Feature(Feature::AnnotationPage), q("27")),
        (Meter::Feature(Feature::OcrCredit), q("28")),
        (
            Meter::Input(InputUnit::Query { over_results: None }),
            q("29"),
        ),
        (Meter::WebSearch(SearchTier::Low), q("30")),
        (
            Meter::Input(InputUnit::Query { over_results: None }),
            q("31"),
        ),
        (
            Meter::Input(InputUnit::Query { over_results: None }),
            q("32"),
        ),
        (Meter::Storage(StorageKind::VectorStore), q("33")),
        (Meter::Feature(Feature::CodeInterpreterSession), q("34")),
        (Meter::Feature(Feature::FileSearchCall), q("35")),
        (Meter::Feature(Feature::ComputerUseTokenIn), q("36")),
        (Meter::Feature(Feature::ComputerUseTokenOut), q("37")),
        (Meter::Feature(Feature::TrainingToken), q("38")),
        (
            Meter::Guardrail(GuardrailUnitName::new("contentPolicyUnits")),
            q("39"),
        ),
        (Meter::Input(InputUnit::TextMessage), q("40")),
        (Meter::Feature(Feature::SandboxSecond), q("41")),
        (Meter::Feature(Feature::SandboxSession), q("42")),
        (Meter::WallClockSecond, q("43")),
        (Meter::Feature(Feature::DbuTokenIn), q("44")),
        (Meter::Feature(Feature::DbuTokenOut), q("45")),
    ];
    // every meter priced at 1 per unit, so each non-zero field becomes exactly one line
    let rates: BTreeMap<Price, UnitPrice> = expected
        .iter()
        .map(|(meter, _)| {
            (
                Price::online(meter.clone(), When::default()),
                UnitPrice::new(Decimal::ONE).unwrap(),
            )
        })
        .collect();
    let every = Prices::new(rates, None, Billing::default(), None);
    let lines = |usage: &Usage| {
        let breakdown = apply(&every, &Adjustments::default(), usage, &ctx(AT_PEAK)).unwrap();
        assert!(breakdown.is_complete());
        breakdown
            .lines
            .into_iter()
            .map(|line| (line.meter, line.quantity))
            .collect::<Vec<_>>()
    };
    assert_eq!(lines(&usage), expected);
    assert_eq!(lines(&Usage::default()), vec![]);
    assert_eq!(
        lines(&service(ServiceUnit::OcrPages, "0")),
        vec![(Meter::Input(InputUnit::Request), n(1))]
    );
}

// ---------------------------------------------------------------- arithmetic failures

#[test]
fn overflow_is_an_error_never_a_wrong_amount() {
    let lowered = entry("claude-haiku-4-5");
    let run = |lowered: &LoweredEntry, usage: &Usage| {
        apply(&lowered.prices, &lowered.adjustments, usage, &ctx(AT_PEAK))
    };
    let prompt = Usage {
        input_uncached: u64::MAX,
        cache_read: 1,
        ..Default::default()
    };
    assert_eq!(
        run(&lowered, &prompt),
        Err(CostError::Usage(UsageError::Overflow))
    );

    let huge = service(
        ServiceUnit::VideoOutSeconds {
            resolution: VideoResolution::new("720p"),
        },
        "79228162514264337593543950335",
    );
    let dear = entry_with(
        "openai/sora-2",
        "output_cost_per_video_per_second",
        json!(2),
    );
    assert_eq!(
        run(&dear, &huge),
        Err(CostError::Money(MoneyError::Overflow))
    );

    // Two lines of 1.8E19 × 3E9 each fit; their sum does not.
    let priced = entry_with(
        "claude-haiku-4-5",
        "output_cost_per_token",
        json!(3_000_000_000u64),
    );
    let mut row = catalog()["claude-haiku-4-5"].as_object().unwrap().clone();
    row.insert("input_cost_per_token".into(), json!(3_000_000_000u64));
    row.insert("output_cost_per_token".into(), json!(3_000_000_000u64));
    let both = lower_entry(&row).unwrap();
    let wide = Usage {
        input_uncached: u64::MAX,
        output_text: u64::MAX,
        ..Default::default()
    };
    assert!(
        run(
            &priced,
            &Usage {
                output_text: u64::MAX,
                ..Default::default()
            }
        )
        .is_ok()
    );
    assert_eq!(
        run(&both, &wide),
        Err(CostError::Money(MoneyError::Overflow))
    );

    // The uplifted rate itself overflows.
    let steep = entry_with("gpt-6-astra", "input_cost_per_token", json!(7.9e28));
    let eu = Usage {
        input_uncached: 1,
        region_class: Some(RegionClass::Eu),
        ..Default::default()
    };
    assert_eq!(
        run(&steep, &eu),
        Err(CostError::Money(MoneyError::Overflow))
    );
}

// ---------------------------------------------------------------- price version

#[test]
fn price_version_round_trips_and_orders_by_catalog_then_overrides() {
    let v = version();
    let wire = serde_json::to_value(v).unwrap();
    assert_eq!(
        wire,
        json!({"catalog": "01JBQ3Z5X7M8N9P0Q1R2S3T4V5", "overrides": 7})
    );
    assert_eq!(serde_json::from_value::<PriceVersion>(wire).unwrap(), v);
    for bad in [
        json!({"catalog": "not-a-ulid", "overrides": 7}),
        json!({"catalog": "01JBQ3Z5X7M8N9P0Q1R2S3T4V5", "overrides": -1}),
        json!({"catalog": "01JBQ3Z5X7M8N9P0Q1R2S3T4V5"}),
        json!({"catalog": "01JBQ3Z5X7M8N9P0Q1R2S3T4V5", "overrides": 7, "extra": 1}),
    ] {
        assert!(serde_json::from_value::<PriceVersion>(bad).is_err());
    }
    let later_overrides = PriceVersion {
        overrides: OverridesRevision(8),
        ..v
    };
    let later_catalog = PriceVersion {
        catalog: CatalogVersionId::from_str("01JBQ3Z5X7M8N9P0Q1R2S3T4V6").unwrap(),
        overrides: OverridesRevision(0),
    };
    assert!(v < later_overrides && later_overrides < later_catalog);
}
