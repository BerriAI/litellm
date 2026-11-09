use std::num::NonZeroU64;
use std::sync::OnceLock;

use jiff::civil::Weekday;
use litellm_domain::cost::key::{PriceKey, TierSuffix};
use litellm_domain::cost::lower::{LoweredEntry, PriceError, lower_entry, parse_price};
use litellm_domain::cost::meter::*;
use litellm_domain::cost::price::*;
use litellm_domain::cost::schedule::{UtcWindow, parse_weekday, weekday_from_iso};
use litellm_domain::money::UnitPrice;
use litellm_domain::usage::{
    GuardrailUnitName, ImageSize, SearchTier, ServiceTier, StorageKind, VideoResolution,
};
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};

type Entry = Map<String, Value>;
type Edit = fn(&mut Entry);

fn catalog() -> &'static Map<String, Value> {
    static CATALOG: OnceLock<Value> = OnceLock::new();
    CATALOG
        .get_or_init(|| litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap())
        .as_object()
        .unwrap()
}

fn edited(name: &str, edit: impl FnOnce(&mut Entry)) -> Entry {
    let mut entry = catalog()[name].as_object().unwrap().clone();
    edit(&mut entry);
    entry
}

fn lowered(name: &str) -> LoweredEntry {
    lower_entry(catalog()[name].as_object().unwrap()).unwrap()
}

fn dec(text: &str) -> Decimal {
    Decimal::from_str_exact(text).unwrap()
}

/// The on-peak online rate through `Prices::billed_rate`; Monday 02:00 UTC is outside every
/// catalog off-peak window.
fn rate_of(p: &Prices, meter: Meter, tier: RateTier, band: Band) -> Option<String> {
    let on_peak: jiff::Timestamp = "2026-11-02T02:00:00Z".parse().unwrap();
    p.billed_rate(&meter, Channel::Online, tier, band, on_peak)
        .map(|found| {
            assert_eq!(found.served, Channel::Online);
            found.price.per_unit().to_string()
        })
}

const TEXT_IN: Meter = Meter::Input(InputUnit::Token(TokenKind::Text));
const TEXT_OUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Text));
const CACHE_READ: Meter = Meter::CacheRead {
    kind: TokenKind::Text,
    mode: CacheReadMode::Implicit,
};

fn over(tokens: u64) -> Band {
    Band::over_prompt_tokens(tokens)
}

// ---------------------------------------------------------------- spec examples

#[test]
fn spec_example_key_parses_into_four_parts() {
    // §6.4 示例
    let k =
        PriceKey::parse("cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority")
            .unwrap();
    assert_eq!(
        k.meter,
        Meter::CacheWrite {
            kind: TokenKind::Text,
            ttl: CacheTtl::TwelveHours
        }
    );
    assert_eq!(k.band, Band::over_prompt_tokens(272_000));
    assert_eq!(k.tier, Some(TierSuffix::Service(RateTier::Priority)));
    assert_eq!(k.cache_ttl, Some(CacheTtl::TwelveHours));
    assert_eq!(
        PriceKey::parse("input_cost_per_token_batches")
            .unwrap()
            .tier,
        Some(TierSuffix::Batches)
    );
    assert_eq!(
        PriceKey::parse("input_cost_per_video_per_second_above_8s_interval")
            .unwrap()
            .meter,
        Meter::Input(InputUnit::VideoSecond {
            over_seconds: NonZeroU64::new(8)
        })
    );
    assert_eq!(PriceKey::parse("max_input_tokens"), None);
}

#[test]
fn price_literals_parse_exactly() {
    for (lit, want) in [
        ("6E-9", "0.000000006"),
        ("1.25E-6", "0.00000125"),
        ("0.0000045", "0.0000045"),
        ("1E-7", "0.0000001"),
    ] {
        let n: serde_json::Number = serde_json::from_str(lit).unwrap();
        assert_eq!(
            parse_price("x", &n).unwrap().per_unit(),
            Decimal::from_str_exact(want).unwrap(),
            "{lit}"
        );
    }
}

#[test]
fn price_literal_errors_name_the_field() {
    let huge: serde_json::Number = serde_json::from_str("1e300").unwrap();
    assert_eq!(
        parse_price("input_cost_per_token", &huge),
        Err(PriceError::InvalidNumber {
            field: "input_cost_per_token".into()
        })
    );
    let negative: serde_json::Number = serde_json::from_str("-1e-6").unwrap();
    assert_eq!(
        parse_price("input_cost_per_token", &negative),
        Err(PriceError::NegativePrice {
            field: "input_cost_per_token".into()
        })
    );
}

#[test]
fn every_pricing_field_in_the_real_catalog_is_recognized() {
    let entries = catalog();
    assert!(entries.len() > 4_000);
    let mut lowered = 0;
    for (name, entry) in entries {
        if name == "sample_spec" {
            continue; // 文档样例，值为说明文字
        }
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let out = lower_entry(obj).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            out.report.unrecognized_pricing.is_empty(),
            "{name}: {:?}",
            out.report.unrecognized_pricing
        );
        lowered += 1;
    }
    assert_eq!(lowered, entries.len() - 1);
}

#[test]
fn claude_haiku_4_5_lowers_to_catalog_rates() {
    let p = lowered("claude-haiku-4-5").prices;
    let std = RateTier::Standard;
    assert_eq!(
        rate_of(&p, TEXT_IN, std, Band::Base).as_deref(),
        Some("0.000001")
    );
    assert_eq!(
        rate_of(&p, TEXT_OUT, std, Band::Base).as_deref(),
        Some("0.000005")
    );
    assert_eq!(
        rate_of(&p, CACHE_READ, std, Band::Base).as_deref(),
        Some("0.0000001")
    );
    let write = |ttl| Meter::CacheWrite {
        kind: TokenKind::Text,
        ttl,
    };
    assert_eq!(
        rate_of(&p, write(CacheTtl::Default), std, Band::Base).as_deref(),
        Some("0.00000125")
    );
    assert_eq!(
        rate_of(&p, write(CacheTtl::OneHour), std, Band::Base).as_deref(),
        Some("0.000002")
    );
    // no flex row: the exact key is absent, `rate` borrows the standard one (Task 16)
    assert_eq!(
        p.get(&Price::online(
            TEXT_IN,
            When {
                tier: RateTier::Flex,
                band: Band::Base
            }
        )),
        None
    );
    assert_eq!(
        rate_of(&p, TEXT_IN, RateTier::Flex, Band::Base).as_deref(),
        Some("0.000001")
    );
    let batch = Price {
        meter: TEXT_IN,
        channel: Channel::Batch,
        when: When::default(),
    };
    assert_eq!(p.get(&batch).unwrap().per_unit(), dec("0.0000005"));
    assert_eq!(p.off_peak(), None);
    assert_eq!(p.free_requests(), None);
    assert_eq!(p.billing(), Billing::default());
}

// ---------------------------------------------------------------- key grammar

#[test]
fn keys_parse_to_their_meters() {
    let image = |label| Meter::Output(OutputUnit::Image(Some(ImageSize::new(label))));
    let second = |label| Meter::Output(OutputUnit::VideoSecond(Some(VideoResolution::new(label))));
    let cases: Vec<(&str, Meter)> = vec![
        ("input_cost_per_token", TEXT_IN),
        ("output_cost_per_token", TEXT_OUT),
        (
            "input_cost_per_audio_token",
            Meter::Input(InputUnit::Token(TokenKind::Audio)),
        ),
        (
            "input_cost_per_image_token",
            Meter::Input(InputUnit::Token(TokenKind::Image)),
        ),
        (
            "input_cost_per_video_token",
            Meter::Input(InputUnit::Token(TokenKind::Video)),
        ),
        (
            "input_cost_per_character",
            Meter::Input(InputUnit::Character),
        ),
        ("input_cost_per_image", Meter::Input(InputUnit::Image)),
        ("input_cost_per_pixel", Meter::Input(InputUnit::Pixel)),
        (
            "input_cost_per_query",
            Meter::Input(InputUnit::Query { over_results: None }),
        ),
        ("input_cost_per_request", Meter::Input(InputUnit::Request)),
        ("input_cost_per_second", Meter::Input(InputUnit::Second)),
        (
            "input_cost_per_text_message",
            Meter::Input(InputUnit::TextMessage),
        ),
        (
            "input_cost_per_audio_per_second",
            Meter::Input(InputUnit::AudioSecond),
        ),
        (
            "input_cost_per_video_per_second",
            Meter::Input(InputUnit::VideoSecond { over_seconds: None }),
        ),
        (
            "output_cost_per_reasoning_token",
            Meter::Output(OutputUnit::ReasoningToken),
        ),
        (
            "output_cost_per_character",
            Meter::Output(OutputUnit::Character),
        ),
        (
            "output_cost_per_image",
            Meter::Output(OutputUnit::Image(None)),
        ),
        ("output_cost_per_pixel", Meter::Output(OutputUnit::Pixel)),
        (
            "output_cost_per_second",
            Meter::Output(OutputUnit::AudioSecond),
        ),
        (
            "output_cost_per_video_per_second",
            Meter::Output(OutputUnit::VideoSecond(None)),
        ),
        (
            "output_cost_per_image_token",
            Meter::Output(OutputUnit::Token(TokenKind::Image)),
        ),
        ("output_cost_per_image_0.5K", image("0.5K")),
        ("output_cost_per_image_1024", image("1024")),
        ("output_cost_per_second_720p", second("720p")),
        ("output_cost_per_second_4k", second("4k")),
        ("cache_read_input_token_cost", CACHE_READ),
        (
            "cache_read_input_audio_token_cost",
            Meter::CacheRead {
                kind: TokenKind::Audio,
                mode: CacheReadMode::Implicit,
            },
        ),
        // spec §6.4: cache_hit is the cache-read price of DeepSeek and others
        ("input_cost_per_token_cache_hit", CACHE_READ),
        (
            "explicit_cache_read_input_token_cost",
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Explicit,
            },
        ),
        (
            "cache_creation_input_token_cost",
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::Default,
            },
        ),
        (
            "cache_creation_input_audio_token_cost",
            Meter::CacheWrite {
                kind: TokenKind::Audio,
                ttl: CacheTtl::Default,
            },
        ),
        (
            "cache_creation_input_token_cost_above_1hr",
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::OneHour,
            },
        ),
        ("cost_per_second", Meter::WallClockSecond),
        (
            "annotation_cost_per_page",
            Meter::Feature(Feature::AnnotationPage),
        ),
        (
            "citation_cost_per_token",
            Meter::Feature(Feature::CitationToken),
        ),
        (
            "code_interpreter_cost_per_session",
            Meter::Feature(Feature::CodeInterpreterSession),
        ),
        (
            "google_maps_grounding_cost_per_query",
            Meter::Feature(Feature::GoogleMapsGroundingQuery),
        ),
        ("ocr_cost_per_credit", Meter::Feature(Feature::OcrCredit)),
        ("ocr_cost_per_page", Meter::Feature(Feature::OcrPage)),
        (
            "browser_open_cost_per_request",
            Meter::Feature(Feature::BrowserOpen),
        ),
        (
            "cost_per_additional_result",
            Meter::Feature(Feature::AdditionalResult),
        ),
        // §6.4 fields the Rust source did not cover
        (
            "file_search_cost_per_1k_calls",
            Meter::Feature(Feature::FileSearchCall),
        ),
        (
            "computer_use_input_cost_per_1k_tokens",
            Meter::Feature(Feature::ComputerUseTokenIn),
        ),
        (
            "computer_use_output_cost_per_1k_tokens",
            Meter::Feature(Feature::ComputerUseTokenOut),
        ),
        (
            "input_dbu_cost_per_token",
            Meter::Feature(Feature::DbuTokenIn),
        ),
        (
            "output_dbu_cost_per_token",
            Meter::Feature(Feature::DbuTokenOut),
        ),
        (
            "training_cost_per_token",
            Meter::Feature(Feature::TrainingToken),
        ),
        (
            "file_search_cost_per_gb_per_day",
            Meter::Storage(StorageKind::FileSearch),
        ),
        (
            "vector_store_cost_per_gb_per_day",
            Meter::Storage(StorageKind::VectorStore),
        ),
    ];
    for (field, meter) in cases {
        let key = PriceKey::parse(field).unwrap_or_else(|| panic!("{field}"));
        assert_eq!(key.meter, meter, "{field}");
        assert_eq!(key.band, Band::Base, "{field}");
        assert_eq!(key.tier, None, "{field}");
        assert!(!key.has_suffix(), "{field}");
        assert_eq!(
            key.cache_ttl.is_some(),
            matches!(key.meter, Meter::CacheWrite { .. }),
            "{field}"
        );
    }
}

#[test]
fn suffixes_set_band_and_tier() {
    let k = PriceKey::parse("output_cost_per_token_above_272k_tokens_priority").unwrap();
    assert_eq!(
        (k.band, k.tier),
        (over(272_000), Some(TierSuffix::Service(RateTier::Priority)))
    );
    assert!(k.has_suffix());
    assert_eq!(
        k.channel_and_when(),
        (
            Channel::Online,
            When {
                tier: RateTier::Priority,
                band: over(272_000)
            }
        )
    );
    // `_above_{N}_tokens` is a plain token count; zero is the base band
    let plain = PriceKey::parse("input_cost_per_token_above_128_tokens").unwrap();
    assert_eq!(plain.band, over(128));
    let zero = PriceKey::parse("input_cost_per_token_above_0k_tokens").unwrap();
    assert_eq!((zero.band, zero.has_suffix()), (Band::Base, false));
    // the TTL tier is part of the base name, the band follows it
    let ttl =
        PriceKey::parse("cache_creation_input_token_cost_above_1hr_above_200k_tokens").unwrap();
    assert_eq!(
        (ttl.cache_ttl, ttl.band),
        (Some(CacheTtl::OneHour), over(200_000))
    );
    let tiers = [
        ("flex", TierSuffix::Service(RateTier::Flex)),
        ("ultrafast", TierSuffix::Service(RateTier::Ultrafast)),
        ("balanced", TierSuffix::Service(RateTier::Balanced)),
        ("decisions", TierSuffix::Decisions),
    ];
    for (word, tier) in tiers {
        let k = PriceKey::parse(&format!("input_cost_per_token_{word}")).unwrap();
        assert_eq!(k.tier, Some(tier));
    }
}

#[test]
fn batch_and_decisions_pick_a_channel_not_a_tier() {
    let when = |band| When {
        tier: RateTier::Standard,
        band,
    };
    let channel = |field: &str| PriceKey::parse(field).unwrap().channel_and_when();
    assert_eq!(
        channel("input_cost_per_token"),
        (Channel::Online, When::default())
    );
    assert_eq!(
        channel("input_cost_per_token_above_200k_tokens_batches"),
        (Channel::Batch, when(over(200_000)))
    );
    assert_eq!(
        channel("input_cost_per_token_decisions"),
        (Channel::Decisions, When::default())
    );
    assert_eq!(
        channel("input_cost_per_token_flex"),
        (
            Channel::Online,
            When {
                tier: RateTier::Flex,
                band: Band::Base
            }
        )
    );
}

#[test]
fn keys_outside_the_grammar_are_rejected() {
    for field in [
        "input_cost_per_tokne",
        "output_cost_per_widget",
        "cost_per_token",
        "input_dbu_cost_per_tokens",
        "input_cost_per_token_above_xk_tokens",
        "input_cost_per_token_above_k_tokens",
        "input_cost_per_token_above__tokens",
        "input_cost_per_token_above_8s_interval",
        "input_cost_per_token_above_99999999999999999999k_tokens",
        "input_cost_per_token_above_18446744073709552k_tokens",
        "input_cost_per_token_above_xs_interval",
        "input_cost_per_token_above_8",
        "cache_read_input_token_cost_above_1hr",
        "cache_read_input_character_cost",
        "cache_creation_input_character_cost",
        "cache_creation_input_token",
        "output_cost_per_image_big",
        "output_cost_per_image_1.K",
        "output_cost_per_second_hd",
        "output_cost_per_second_720",
        "telepathy_cost_per_page",
        "",
    ] {
        assert_eq!(PriceKey::parse(field), None, "{field}");
    }
}

#[test]
fn video_interval_zero_is_the_base_interval() {
    let key = PriceKey::parse("input_cost_per_video_per_second_above_0s_interval").unwrap();
    assert_eq!(
        key.meter,
        Meter::Input(InputUnit::VideoSecond { over_seconds: None })
    );
}

// ---------------------------------------------------------------- data types

#[test]
fn service_tier_splits_into_channel_and_rate_tier() {
    use Channel::*;
    use RateTier as R;
    for (tier, want) in [
        (ServiceTier::Standard, (Online, R::Standard)),
        (ServiceTier::Batch, (Batch, R::Standard)),
        (ServiceTier::Flex, (Online, R::Flex)),
        (ServiceTier::Priority, (Online, R::Priority)),
        (ServiceTier::Ultrafast, (Online, R::Ultrafast)),
        (ServiceTier::Balanced, (Online, R::Balanced)),
        (ServiceTier::Decisions, (Decisions, R::Standard)),
    ] {
        assert_eq!(<(Channel, RateTier)>::from(tier), want);
    }
}

#[test]
fn zero_floor_band_is_base() {
    assert_eq!(Band::over_prompt_tokens(0), Band::Base);
    assert_eq!(
        Band::over_prompt_tokens(272_000),
        Band::OverPromptTokens(NonZeroU64::new(272_000).unwrap())
    );
}

#[test]
fn off_peak_needs_a_rate() {
    let schedule = litellm_domain::cost::schedule::Schedule {
        windows: Vec::new(),
        weekday_timezone: None,
    };
    assert_eq!(
        OffPeak::new(schedule.clone(), OffPeakRates::default()),
        None
    );
    let rates = OffPeakRates {
        output: UnitPrice::new(dec("0.000001")).ok(),
        ..OffPeakRates::default()
    };
    assert!(OffPeak::new(schedule, rates).is_some());
}

#[test]
fn schedule_text_parsers() {
    let window = |s| UtcWindow::parse(s).map(|w| (w.start_minute, w.end_minute));
    assert_eq!(window("10:00-18:30"), Some((600, 1110)));
    assert_eq!(window("22:00-02:00"), Some((1320, 120)));
    assert_eq!(window("00:00-00:00"), Some((0, 0)));
    for bad in [
        "25:00-01:00",
        "10:60-11:00",
        "9:00-10:00",
        "10:00",
        "10:0-11:00",
        "ab:00-01:00",
        "10:ab-11:00",
        "10:00-ab:00",
        "1000-1100",
    ] {
        assert_eq!(window(bad), None, "{bad}");
    }
    let days = [
        (1, Weekday::Monday),
        (2, Weekday::Tuesday),
        (3, Weekday::Wednesday),
        (4, Weekday::Thursday),
        (5, Weekday::Friday),
        (6, Weekday::Saturday),
        (7, Weekday::Sunday),
    ];
    for (number, day) in days {
        assert_eq!(weekday_from_iso(number), Some(day));
    }
    assert_eq!(
        (
            weekday_from_iso(0),
            weekday_from_iso(8),
            weekday_from_iso(300)
        ),
        (None, None, None)
    );
    let names = [
        ("mon", Weekday::Monday),
        ("Monday", Weekday::Monday),
        ("tue", Weekday::Tuesday),
        ("tues", Weekday::Tuesday),
        ("tuesday", Weekday::Tuesday),
        ("wed", Weekday::Wednesday),
        ("wednesday", Weekday::Wednesday),
        ("thu", Weekday::Thursday),
        ("thur", Weekday::Thursday),
        ("thurs", Weekday::Thursday),
        ("thursday", Weekday::Thursday),
        ("fri", Weekday::Friday),
        ("friday", Weekday::Friday),
        ("sat", Weekday::Saturday),
        ("SATURDAY", Weekday::Saturday),
        (" sun ", Weekday::Sunday),
        ("sunday", Weekday::Sunday),
    ];
    for (name, day) in names {
        assert_eq!(parse_weekday(name), Some(day), "{name}");
    }
    assert_eq!((parse_weekday("someday"), parse_weekday("")), (None, None));
}

// ---------------------------------------------------------------- lowering real entries

#[test]
fn token_tiers_become_bands() {
    let p = lowered("dashscope/qwen-flash").prices;
    let std = RateTier::Standard;
    assert_eq!(
        rate_of(&p, TEXT_IN, std, Band::Base).as_deref(),
        Some("0.00000005")
    );
    assert_eq!(
        rate_of(&p, TEXT_OUT, std, Band::Base).as_deref(),
        Some("0.0000004")
    );
    assert_eq!(
        rate_of(&p, TEXT_IN, std, over(256_000)).as_deref(),
        Some("0.00000025")
    );
    assert_eq!(
        rate_of(&p, TEXT_OUT, std, over(256_000)).as_deref(),
        Some("0.000002")
    );
    // dashscope bills the whole call in the tier the input picks
    assert_eq!(p.billing().tier_scope, TierScope::WholeCall);
}

#[test]
fn result_tiers_stay_in_their_query_meter() {
    let p = lowered("exa_ai/search").prices;
    let query = |over_results| Meter::Input(InputUnit::Query { over_results });
    let std = RateTier::Standard;
    assert_eq!(
        rate_of(&p, query(None), std, Band::Base).as_deref(),
        Some("0.005")
    );
    assert_eq!(
        rate_of(&p, query(NonZeroU64::new(25)), std, Band::Base).as_deref(),
        Some("0.025")
    );
    assert_eq!(p.billing().tier_scope, TierScope::PerMeter);
}

#[test]
fn search_context_and_free_requests() {
    let out = lowered("gemini-2.5-flash");
    let std = RateTier::Standard;
    for tier in [SearchTier::Low, SearchTier::Medium, SearchTier::High] {
        assert_eq!(
            rate_of(&out.prices, Meter::WebSearch(tier), std, Band::Base).as_deref(),
            Some("0.035")
        );
    }
    assert_eq!(
        rate_of(
            &out.prices,
            Meter::Feature(Feature::GoogleMapsGroundingQuery),
            std,
            Band::Base
        )
        .as_deref(),
        Some("0.025")
    );
    assert_eq!(
        out.prices.free_requests(),
        Some(&FreeRequests {
            count: 1500,
            period: FreePeriod::Day,
            shared_group: Some("gemini-2-flash".into())
        })
    );
    // flex and priority rates sit on the rate tier, batches on the channel
    assert_eq!(
        rate_of(&out.prices, TEXT_IN, RateTier::Priority, Band::Base).as_deref(),
        Some("0.00000054")
    );
    assert_eq!(out.prices.billing().web_search, WebSearchUnit::PerPrompt);
    assert_eq!(
        lowered("gemini-3-pro-image").prices.billing().web_search,
        WebSearchUnit::PerQuery
    );
}

#[test]
fn web_search_unit_defaults_to_per_query_except_for_gemini() {
    let unit = |name: &str| lowered(name).prices.billing().web_search;
    // Absent field: Gemini on the Gemini API or Vertex AI bills per prompt
    // (Python llms/__init__.py routes these to gemini/cost_calculator.py:65).
    assert_eq!(unit("gemini/gemini-2.5-flash"), WebSearchUnit::PerPrompt);
    assert_eq!(unit("gemini-2.5-flash"), WebSearchUnit::PerPrompt);
    // Everyone else, Claude on Vertex AI included, bills per query.
    assert_eq!(unit("claude-sonnet-4-5"), WebSearchUnit::PerQuery);
    assert_eq!(unit("vertex_ai/claude-haiku-4-5"), WebSearchUnit::PerQuery);
    assert_eq!(unit("gpt-4o-search-preview"), WebSearchUnit::PerQuery);
    // An explicit unit wins over the provider default.
    let per_prompt = edited("claude-sonnet-4-5", |m| {
        m.insert("web_search_billing_unit".into(), json!("per_prompt"));
    });
    assert_eq!(
        lower_entry(&per_prompt)
            .unwrap()
            .prices
            .billing()
            .web_search,
        WebSearchUnit::PerPrompt
    );
}

#[test]
fn chat_input_cost_per_second_is_the_wall_clock_price() {
    let name = "bedrock/*/1-month-commitment/cohere.command-light-text-v14";
    let p = lowered(name).prices;
    assert_eq!(
        rate_of(&p, Meter::WallClockSecond, RateTier::Standard, Band::Base).as_deref(),
        Some("0.001902")
    );
    assert!(!p.prices_any(|meter| *meter == Meter::Input(InputUnit::Second)));
    // Transcription and realtime rows keep input_cost_per_second as audio seconds.
    assert!(
        lowered("whisper-1")
            .prices
            .prices_any(|meter| *meter == Meter::Input(InputUnit::Second))
    );
    let differ = edited(name, |m| {
        m.insert("input_cost_per_second".into(), json!(0.002));
    });
    assert!(matches!(
        fails(differ),
        PriceError::ConflictingPrice { field }
            if field == "input_cost_per_second" || field == "cost_per_second"
    ));
}

#[test]
fn guardrail_units_become_meters() {
    let p = lowered("bedrock/guardrails").prices;
    let unit = |name| Meter::Guardrail(GuardrailUnitName::new(name));
    let std = RateTier::Standard;
    assert_eq!(
        rate_of(&p, unit("contentPolicyUnits"), std, Band::Base).as_deref(),
        Some("0.00015")
    );
    assert_eq!(
        rate_of(&p, unit("wordPolicyUnits"), std, Band::Base).as_deref(),
        Some("0.0")
    );
    assert_eq!(p.billing().wall_clock, WallClock::Never);
}

#[test]
fn uplifts_become_adjustments() {
    let eu = Uplift::Residency(Residency::Eu);
    let us = Uplift::Residency(Residency::Us);
    let residency = lowered("gpt-6-astra").adjustments;
    assert_eq!(residency.get(&eu), Some(dec("1.1")));
    assert_eq!(residency.get(&us), Some(dec("1.1")));
    assert_eq!(residency.get(&Uplift::NonGlobalEndpoint), None);
    let regional = lowered("vertex_ai/gemini-3.5-flash").adjustments;
    assert_eq!(regional.get(&Uplift::NonGlobalEndpoint), Some(dec("1.1")));
    assert_eq!(regional.get(&eu), None);
}

#[test]
fn off_peak_lowers_schedule_and_rates() {
    let out = lowered("deepseek-flash").prices;
    let off_peak = out.off_peak().unwrap();
    let rates = off_peak.rates();
    assert_eq!(rates.input.unwrap().per_unit(), dec("0.00000015"));
    assert_eq!(rates.output.unwrap().per_unit(), dec("0.0000006"));
    assert_eq!(rates.cache_read.unwrap().per_unit(), dec("0.000000003"));
    assert_eq!(
        (
            rates.explicit_cache_read,
            rates.cache_write,
            rates.reasoning
        ),
        (None, None, None)
    );
    let schedule = off_peak.schedule();
    assert_eq!(schedule.weekday_timezone, None);
    assert_eq!(schedule.windows.len(), 2);
    assert_eq!(schedule.windows[0].hours.len(), 3);
    assert_eq!(
        schedule.windows[0].weekdays,
        Some(vec![
            Weekday::Monday,
            Weekday::Tuesday,
            Weekday::Wednesday,
            Weekday::Thursday,
            Weekday::Friday
        ])
    );
    assert_eq!(schedule.windows[1].hours.len(), 1);
    assert_eq!(
        schedule.windows[1].weekdays,
        Some(vec![Weekday::Saturday, Weekday::Sunday])
    );
    // the online price stays the base price
    assert_eq!(
        rate_of(&out, TEXT_IN, RateTier::Standard, Band::Base).as_deref(),
        Some("0.0000003")
    );
    let zoned = lowered("tencent/deepseek-v4.1-flash").prices;
    let zone = zoned
        .off_peak()
        .unwrap()
        .schedule()
        .weekday_timezone
        .clone()
        .unwrap();
    assert_eq!(zone.iana_name(), Some("Asia/Shanghai"));
}

#[test]
fn billing_reads_provider_and_mode() {
    assert_eq!(
        lowered("azure/speech/azure-tts").prices.billing().text_unit,
        TextUnit::Character
    );
    assert_eq!(
        lowered("claude-haiku-4-5").prices.billing().text_unit,
        TextUnit::Token
    );
    assert_eq!(
        lowered("assemblyai/best").prices.billing().wall_clock,
        WallClock::AudioFile
    );
    assert_eq!(
        lowered("claude-haiku-4-5").prices.billing().wall_clock,
        WallClock::ResponseTime
    );
    assert_eq!(
        lowered("1024-x-1024/50-steps/bedrock/amazon.nova-canvas-v1:0")
            .prices
            .billing()
            .wall_clock,
        WallClock::Never
    );
    assert_eq!(
        lowered("fireworks-ai-above-16b")
            .prices
            .billing()
            .cache_read_fallback,
        CacheReadFallback::HalfInputRate
    );
    assert_eq!(
        lowered("claude-haiku-4-5")
            .prices
            .billing()
            .cache_read_fallback,
        CacheReadFallback::InputRate
    );
    assert_eq!(
        lowered("xai/grok-4.20-0309-reasoning")
            .prices
            .billing()
            .band_edge,
        BandEdge::Inclusive
    );
    assert_eq!(
        lowered("claude-haiku-4-5").prices.billing().band_edge,
        BandEdge::Exclusive
    );
    let mode_less = edited("claude-haiku-4-5", |m| {
        m.remove("mode");
    });
    assert_eq!(
        lower_entry(&mode_less).unwrap().prices.billing().wall_clock,
        WallClock::ResponseTime
    );
}

#[test]
fn tier_and_band_variants_of_real_rows_are_kept_apart() {
    let p = lowered("gpt-6-astra").prices;
    let key = Price {
        meter: TEXT_IN,
        channel: Channel::Batch,
        when: When {
            tier: RateTier::Standard,
            band: over(272_000),
        },
    };
    assert!(p.get(&key).is_some());
    let write = Meter::CacheWrite {
        kind: TokenKind::Text,
        ttl: CacheTtl::TwelveHours,
    };
    assert_eq!(
        rate_of(&p, write, RateTier::Priority, over(272_000)).as_deref(),
        Some("0.0001")
    );
}

#[test]
fn real_entries_with_other_units_lower_exactly() {
    let std = RateTier::Standard;
    let p = lowered("databricks/databricks-bge-large-en").prices;
    assert_eq!(
        rate_of(&p, Meter::Feature(Feature::DbuTokenIn), std, Band::Base).as_deref(),
        Some("0.000001429")
    );
    let p = lowered("fal_ai/fal-ai/nano-banana-2").prices;
    let image = Meter::Output(OutputUnit::Image(Some(ImageSize::new("0.5K"))));
    assert_eq!(rate_of(&p, image, std, Band::Base).as_deref(), Some("0.06"));
    let p = lowered("multimodalembedding").prices;
    let interval = Meter::Input(InputUnit::VideoSecond {
        over_seconds: NonZeroU64::new(15),
    });
    assert_eq!(
        rate_of(&p, interval, std, Band::Base).as_deref(),
        Some("0.002")
    );
    let p = lowered("azure/container").prices;
    assert_eq!(
        rate_of(
            &p,
            Meter::Feature(Feature::CodeInterpreterSession),
            std,
            Band::Base
        )
        .as_deref(),
        Some("0.033")
    );
    let p = lowered("deepseek/deepseek-chat").prices;
    assert_eq!(
        rate_of(&p, CACHE_READ, std, Band::Base).as_deref(),
        Some("0.000000028")
    );
}

// ---------------------------------------------------------------- per-1k fields (spec §6.4 table)

#[test]
fn per_thousand_fields_are_stored_per_unit() {
    // values from the Python reference docstrings: OpenAI $2.50/1k calls, Azure $0.003 and $0.012 per 1K tokens
    let entry = json!({
        "litellm_provider": "azure",
        "file_search_cost_per_1k_calls": 2.5,
        "computer_use_input_cost_per_1k_tokens": 0.003,
        "computer_use_output_cost_per_1k_tokens": 0.012,
        "file_search_cost_per_gb_per_day": 0.1,
        "vector_store_cost_per_gb_per_day": 0.1
    });
    let p = lower_entry(entry.as_object().unwrap()).unwrap().prices;
    let std = RateTier::Standard;
    let rate = |m| rate_of(&p, m, std, Band::Base);
    assert_eq!(
        rate(Meter::Feature(Feature::FileSearchCall)).as_deref(),
        Some("0.0025")
    );
    assert_eq!(
        rate(Meter::Feature(Feature::ComputerUseTokenIn)).as_deref(),
        Some("0.000003")
    );
    assert_eq!(
        rate(Meter::Feature(Feature::ComputerUseTokenOut)).as_deref(),
        Some("0.000012")
    );
    assert_eq!(
        rate(Meter::Storage(StorageKind::FileSearch)).as_deref(),
        Some("0.1")
    );
    assert_eq!(
        rate(Meter::Storage(StorageKind::VectorStore)).as_deref(),
        Some("0.1")
    );
}

// ---------------------------------------------------------------- report

#[test]
fn unknown_pricing_keys_are_reported_not_priced() {
    let entry = edited("claude-haiku-4-5", |m| {
        m.insert("telepathy_cost_per_page".into(), json!(1.0));
        m.insert("max_input_tokens_x".into(), json!(1));
        m.insert("input_cost_per_token_cache_hit".into(), Value::Null);
    });
    let out = lower_entry(&entry).unwrap();
    assert_eq!(
        out.report
            .unrecognized_pricing
            .into_iter()
            .collect::<Vec<_>>(),
        ["telepathy_cost_per_page"]
    );
}

#[test]
fn null_prices_are_absent() {
    let entry = edited("claude-haiku-4-5", |m| {
        m.insert("input_cost_per_token".into(), Value::Null);
    });
    let p = lower_entry(&entry).unwrap().prices;
    assert_eq!(rate_of(&p, TEXT_IN, RateTier::Standard, Band::Base), None);
}

// ---------------------------------------------------------------- fail closed

fn fails(entry: Entry) -> PriceError {
    lower_entry(&entry).unwrap_err()
}

fn shape_field(entry: Entry) -> String {
    match fails(entry) {
        PriceError::InvalidShape { field } => field,
        other => panic!("expected InvalidShape, got {other:?}"),
    }
}

#[test]
fn bad_flat_prices_fail_the_entry() {
    let set = |key: &'static str, value: Value| {
        edited("claude-haiku-4-5", move |m| {
            m.insert(key.into(), value);
        })
    };
    assert_eq!(
        fails(set("input_cost_per_token", json!(1e300))),
        PriceError::InvalidNumber {
            field: "input_cost_per_token".into()
        }
    );
    assert_eq!(
        fails(set("output_cost_per_token", json!(-1e-6))),
        PriceError::NegativePrice {
            field: "output_cost_per_token".into()
        }
    );
    assert_eq!(
        shape_field(set("input_cost_per_token", json!("0.000001"))),
        "input_cost_per_token"
    );
    assert_eq!(
        fails(set("computer_use_input_cost_per_1k_tokens", json!(1e300))),
        PriceError::InvalidNumber {
            field: "computer_use_input_cost_per_1k_tokens".into()
        }
    );
}

#[test]
fn spellings_of_one_price_must_agree() {
    // cache_hit is the cache-read price; a different value is a conflict, not a silent pick
    let entry = edited("deepseek/deepseek-chat", |m| {
        m.insert("input_cost_per_token_cache_hit".into(), json!(9e-8));
    });
    assert_eq!(
        fails(entry),
        PriceError::ConflictingPrice {
            field: "input_cost_per_token_cache_hit".into()
        }
    );
}

#[test]
fn bad_tier_blocks_fail_the_entry() {
    let tiered = |value: Value| {
        edited("dashscope/qwen-flash", move |m| {
            m.insert("tiered_pricing".into(), value);
        })
    };
    let row = |range: Value, extra: Value| {
        let mut row = json!({"input_cost_per_token": 5e-8, "range": range});
        row.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        row
    };
    assert_eq!(
        shape_field(tiered(json!({"range": [0, 1]}))),
        "tiered_pricing"
    );
    assert_eq!(shape_field(tiered(json!([3]))), "tiered_pricing[0]");
    assert_eq!(
        shape_field(tiered(json!([row(json!([0, 1, 2]), json!({}))]))),
        "tiered_pricing[0].range"
    );
    assert_eq!(
        shape_field(tiered(json!([row(json!("0-1"), json!({}))]))),
        "tiered_pricing[0].range"
    );
    assert_eq!(
        shape_field(tiered(json!([row(json!([0.5, 1]), json!({}))]))),
        "tiered_pricing[0].range"
    );
    assert_eq!(
        shape_field(tiered(json!([row(json!([-1, 1]), json!({}))]))),
        "tiered_pricing[0].range"
    );
    // a valid start with a malformed end
    assert_eq!(
        shape_field(tiered(json!([row(json!([0, 0.5]), json!({}))]))),
        "tiered_pricing[0].range"
    );
    assert_eq!(
        shape_field(tiered(json!([row(json!(["a", 1]), json!({}))]))),
        "tiered_pricing[0].range"
    );
    assert_eq!(
        fails(tiered(json!([row(json!([1e300, 1e301]), json!({}))]))),
        PriceError::InvalidNumber {
            field: "tiered_pricing[0].range".into()
        }
    );
    assert_eq!(
        shape_field(tiered(json!([row(
            json!([0, 1]),
            json!({"typo_cost": 1.0})
        )]))),
        "tiered_pricing[0].typo_cost"
    );
    assert_eq!(
        shape_field(tiered(json!([row(
            json!([0, 1]),
            json!({"output_cost_per_token_batches": 1e-6})
        )]))),
        "tiered_pricing[0].output_cost_per_token_batches"
    );
    assert_eq!(
        shape_field(tiered(json!([row(
            json!([0, 1]),
            json!({"max_results_range": [0, 1]})
        )]))),
        "tiered_pricing[0]"
    );
    assert_eq!(
        shape_field(tiered(json!([{"input_cost_per_token": 5e-8}]))),
        "tiered_pricing[0]"
    );
    // results tiers can only price queries
    assert_eq!(
        shape_field(tiered(
            json!([{"input_cost_per_token": 5e-8, "max_results_range": [0, 1]}])
        )),
        "tiered_pricing[0].input_cost_per_token"
    );
    // a results range must be a [start, end] pair
    assert_eq!(
        shape_field(tiered(
            json!([{"input_cost_per_query": 0.005, "max_results_range": "0-1"}])
        )),
        "tiered_pricing[0].max_results_range"
    );
    // a price in a row must be a number
    assert_eq!(
        shape_field(tiered(
            json!([{"input_cost_per_token": "x", "range": [0, 1]}])
        )),
        "tiered_pricing[0].input_cost_per_token"
    );
}

#[test]
fn bad_tier_ladders_fail_the_entry() {
    let tiered = |rows: Value| {
        edited("dashscope/qwen-flash", move |m| {
            m.insert("tiered_pricing".into(), rows);
        })
    };
    let tokens =
        |start: u64, end: u64| json!({"input_cost_per_token": 5e-8, "range": [start, end]});
    let results = |start: u64, end: u64| json!({"input_cost_per_query": 0.005, "max_results_range": [start, end]});
    assert_eq!(
        shape_field(tiered(json!([tokens(10, 5)]))),
        "tiered_pricing[0]"
    );
    assert_eq!(
        shape_field(tiered(json!([tokens(5, 10)]))),
        "tiered_pricing[0]"
    );
    assert_eq!(
        shape_field(tiered(json!([tokens(0, 10), tokens(11, 20)]))),
        "tiered_pricing[1]"
    );
    assert_eq!(
        shape_field(tiered(json!([results(2, 10)]))),
        "tiered_pricing[0]"
    );
    assert_eq!(
        shape_field(tiered(json!([results(0, 10), results(10, 20)]))),
        "tiered_pricing[1]"
    );
    assert_eq!(
        shape_field(tiered(json!([tokens(0, 10), results(0, 10)]))),
        "tiered_pricing"
    );
    // rows given out of order are sorted by their start before the ladder is checked
    assert!(lower_entry(&tiered(json!([tokens(10, 20), tokens(0, 10)]))).is_ok());
    // an empty list has no tiers
    assert!(lower_entry(&tiered(json!([]))).is_ok());
    // bands cannot come from both `_above_` keys and `tiered_pricing`
    let two_sources = edited("dashscope/qwen-flash", |m| {
        m.insert("input_cost_per_token_above_200k_tokens".into(), json!(1e-6));
    });
    assert_eq!(
        shape_field(two_sources),
        "input_cost_per_token_above_200k_tokens"
    );
}

#[test]
fn bad_blocks_fail_the_entry() {
    let set = |name: &str, key: &'static str, value: Value| {
        edited(name, move |m| {
            m.insert(key.into(), value);
        })
    };
    let haiku = "claude-haiku-4-5";
    assert_eq!(
        shape_field(set(haiku, "search_context_cost_per_query", json!(1))),
        "search_context_cost_per_query"
    );
    assert_eq!(
        shape_field(set(
            haiku,
            "search_context_cost_per_query",
            json!({"search_context_size_huge": 1.0})
        )),
        "search_context_cost_per_query.search_context_size_huge"
    );
    assert_eq!(
        shape_field(set(
            haiku,
            "search_context_cost_per_query",
            json!({"search_context_size_low": "1"})
        )),
        "search_context_cost_per_query.search_context_size_low"
    );
    assert_eq!(
        fails(set(
            "bedrock/guardrails",
            "guardrail_cost_per_unit",
            json!({"contentPolicyUnits": -1.0})
        )),
        PriceError::NegativePrice {
            field: "guardrail_cost_per_unit.contentPolicyUnits".into()
        }
    );
    for bad in [
        json!(5),
        json!({"count": 1}),
        json!({"count": -1, "period": "day"}),
        json!({"count": 1, "period": "day", "typo": 1}),
        json!({"count": 1, "period": "week"}),
        json!({"count": 1, "period": "Day"}),
    ] {
        assert_eq!(
            shape_field(set(haiku, "search_free_requests", bad)),
            "search_free_requests"
        );
    }
    let free = lower_entry(&set(
        haiku,
        "search_free_requests",
        json!({"count": 5, "period": "month"}),
    ))
    .unwrap();
    assert_eq!(
        free.prices.free_requests(),
        Some(&FreeRequests {
            count: 5,
            period: FreePeriod::Month,
            shared_group: None
        })
    );
}

#[test]
fn bad_uplifts_and_attributes_fail_the_entry() {
    let set = |key: &'static str, value: Value| {
        edited("gpt-6-astra", move |m| {
            m.insert(key.into(), value);
        })
    };
    assert_eq!(
        fails(set("regional_processing_uplift_multiplier_eu", json!(0.5))),
        PriceError::InvalidNumber {
            field: "regional_processing_uplift_multiplier_eu".into()
        }
    );
    assert_eq!(
        shape_field(set("regional_endpoint_uplift_multiplier", json!("1.1"))),
        "regional_endpoint_uplift_multiplier"
    );
    assert_eq!(
        shape_field(set("litellm_provider", json!(7))),
        "litellm_provider"
    );
    assert_eq!(shape_field(set("mode", json!(7))), "mode");
    assert_eq!(
        shape_field(set("web_search_billing_unit", json!("per_week"))),
        "web_search_billing_unit"
    );
    assert_eq!(
        shape_field(set("web_search_billing_unit", json!(true))),
        "web_search_billing_unit"
    );
}

#[test]
fn bad_off_peak_blocks_fail_the_entry() {
    let with = |edit: fn(&mut Entry)| {
        edited("tencent/deepseek-v4.1-flash", move |m| {
            edit(
                m.get_mut("off_peak_pricing")
                    .unwrap()
                    .as_object_mut()
                    .unwrap(),
            );
        })
    };
    let not_object = edited("deepseek-flash", |m| {
        m.insert("off_peak_pricing".into(), json!(true));
    });
    assert_eq!(shape_field(not_object), "off_peak_pricing");
    let cases: Vec<(Edit, &str)> = vec![
        (
            |b| {
                b.insert("hours_utc".into(), json!(5));
            },
            "off_peak_pricing.hours_utc",
        ),
        (
            |b| {
                b.insert("hours_utc".into(), json!([5]));
            },
            "off_peak_pricing.hours_utc",
        ),
        (
            |b| {
                b.insert("hours_utc".into(), json!([]));
            },
            "off_peak_pricing.hours_utc",
        ),
        (
            |b| {
                b.insert("hours_utc".into(), json!("25:00-01:00"));
            },
            "off_peak_pricing.hours_utc",
        ),
        (
            |b| {
                b.insert("windows".into(), json!([]));
            },
            "off_peak_pricing.windows",
        ),
        (
            |b| {
                b.insert("windows".into(), json!(3));
            },
            "off_peak_pricing.windows",
        ),
        (
            |b| {
                b.insert("windows".into(), json!([3]));
            },
            "off_peak_pricing.windows[0]",
        ),
        (
            |b| {
                b.insert("windows".into(), json!([{"weekdays": [1]}]));
            },
            "off_peak_pricing.windows[0]",
        ),
        (
            |b| {
                b.insert(
                    "windows".into(),
                    json!([{"hours_utc": "00:00-01:00", "typo": 1}]),
                );
            },
            "off_peak_pricing.windows[0].typo",
        ),
        (
            |b| {
                b.insert(
                    "windows".into(),
                    json!([{"hours_utc": "00:00-01:00", "weekdays": []}]),
                );
            },
            "off_peak_pricing.windows[0].weekdays",
        ),
        (
            |b| {
                b.insert(
                    "windows".into(),
                    json!([{"hours_utc": "00:00-01:00", "weekdays": 1}]),
                );
            },
            "off_peak_pricing.windows[0].weekdays",
        ),
        (
            |b| {
                b.insert(
                    "windows".into(),
                    json!([{"hours_utc": "00:00-01:00", "weekdays": [9]}]),
                );
            },
            "off_peak_pricing.windows[0].weekdays",
        ),
        (
            |b| {
                b.insert(
                    "windows".into(),
                    json!([{"hours_utc": "00:00-01:00", "weekdays": ["someday"]}]),
                );
            },
            "off_peak_pricing.windows[0].weekdays",
        ),
        (
            |b| {
                b.insert(
                    "windows".into(),
                    json!([{"hours_utc": "00:00-01:00", "weekdays": [true]}]),
                );
            },
            "off_peak_pricing.windows[0].weekdays",
        ),
        (
            |b| {
                b.insert("weekday_timezone".into(), json!("Mars/Base"));
            },
            "off_peak_pricing.weekday_timezone",
        ),
        (
            |b| {
                b.insert("weekday_timezone".into(), json!(8));
            },
            "off_peak_pricing.weekday_timezone",
        ),
        (
            |b| {
                b.insert("typo_cost".into(), json!(1.0));
            },
            "off_peak_pricing.typo_cost",
        ),
        (
            |b| {
                b.insert("input_cost_per_token_batches".into(), json!(1e-7));
            },
            "off_peak_pricing.input_cost_per_token_batches",
        ),
        (
            |b| {
                b.insert("input_cost_per_audio_token".into(), json!(1e-7));
            },
            "off_peak_pricing.input_cost_per_audio_token",
        ),
    ];
    for (edit, field) in cases {
        assert_eq!(shape_field(with(edit)), field);
    }
    // a malformed hours_utc inside a listed window, and a malformed rate in the block
    assert_eq!(
        shape_field(with(|b| {
            b.insert("windows".into(), json!([{"hours_utc": 5}]));
        })),
        "off_peak_pricing.windows[0].hours_utc"
    );
    assert_eq!(
        shape_field(with(|b| {
            b.insert("input_cost_per_token".into(), json!("x"));
        })),
        "off_peak_pricing.input_cost_per_token"
    );
    assert_eq!(
        fails(with(|b| {
            b.insert("input_cost_per_token_cache_hit".into(), json!(9e-9));
        })),
        PriceError::ConflictingPrice {
            field: "off_peak_pricing.input_cost_per_token_cache_hit".into()
        }
    );
    // no hours, and no rates, are both errors
    assert_eq!(
        shape_field(with(|b| {
            b.remove("windows");
        })),
        "off_peak_pricing"
    );
    assert_eq!(
        shape_field(with(|b| {
            for key in [
                "input_cost_per_token",
                "output_cost_per_token",
                "cache_read_input_token_cost",
            ] {
                b.remove(key);
            }
        })),
        "off_peak_pricing"
    );
}

#[test]
fn off_peak_lowers_every_text_rate_slot() {
    let entry = json!({
        "litellm_provider": "deepseek",
        "off_peak_pricing": {
            "hours_utc": ["00:00-01:00"],
            "windows": [{"hours_utc": "02:00-03:00"}],
            "input_cost_per_token": 1e-7,
            "output_cost_per_token": 2e-7,
            "output_cost_per_reasoning_token": 3e-7,
            "cache_read_input_token_cost": 4e-7,
            "explicit_cache_read_input_token_cost": 5e-7,
            "cache_creation_input_token_cost": 6e-7,
            "input_cost_per_token_cache_hit": 4e-7
        }
    });
    let p = lower_entry(entry.as_object().unwrap()).unwrap().prices;
    let rates = *p.off_peak().unwrap().rates();
    let per_unit = |r: Option<UnitPrice>| r.unwrap().per_unit().to_string();
    assert_eq!(per_unit(rates.input), "0.0000001");
    assert_eq!(per_unit(rates.output), "0.0000002");
    assert_eq!(per_unit(rates.reasoning), "0.0000003");
    assert_eq!(per_unit(rates.cache_read), "0.0000004");
    assert_eq!(per_unit(rates.explicit_cache_read), "0.0000005");
    assert_eq!(per_unit(rates.cache_write), "0.0000006");
    let schedule = p.off_peak().unwrap().schedule();
    assert_eq!(schedule.windows.len(), 2);
    assert_eq!(schedule.windows[0].weekdays, None);
    assert_eq!(schedule.windows[1].weekdays, None);
}
