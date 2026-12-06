use std::collections::BTreeMap;

use litellm_domain::cost::apply::{CostError, apply};
use litellm_domain::cost::bound::{
    BOUND_REQUIRED, BilledUnits, BoundInputs, BoundUnit, ImageTierBound, PRICE_MISSING,
    PRICE_REQUIRED, Unboundable, UpperBound, apply_estimate_margin, exceeds, image_service_unit,
    meter_label, output_cap, price_upper_bound, require_prices, server_tool_calls_bound,
    token_bound_usage, unit_upper_bound,
};
use litellm_domain::cost::lower::{LoweredEntry, lower_entry};
use litellm_domain::cost::meter::{
    CacheReadMode, CacheTtl, Feature, InputUnit, Meter, OutputUnit, TokenKind,
};
use litellm_domain::cost::price::Prices;
use litellm_domain::money::{MoneyError, Quantity};
use litellm_domain::usage::normalize::UsageError;
use litellm_domain::usage::{
    GuardrailUnitName, ImageQuality, ImageSize, SearchTier, ServerToolKind, ServiceTier,
    ServiceUnit, StorageKind, Usage, UsageSource,
};
use rust_decimal::Decimal;

use super::cost_apply::{ctx, dec, entry, entry_with, money};

const AT_PEAK: &str = "2026-11-02T02:00:00Z";
const AT_OFF_PEAK: &str = "2026-11-02T05:00:00Z";

fn q(n: u64) -> Quantity {
    Quantity::from_u64(n)
}

fn bound(unit: BoundUnit, inp: &BoundInputs) -> Result<Quantity, Unboundable> {
    unit_upper_bound(unit, inp)
}

fn unbound(unit: &'static str, reason: &'static str) -> Result<Quantity, Unboundable> {
    Err(Unboundable { unit, reason })
}

#[test]
fn token_bound_multiplies_output_by_n() {
    let inp = BoundInputs {
        input_tokens: Some(1000),
        output_cap: Some(256),
        n: 3,
        ..BoundInputs::default()
    };
    assert_eq!(bound(BoundUnit::InputUncached, &inp), Ok(q(1000)));
    assert_eq!(bound(BoundUnit::OutputText, &inp), Ok(q(768)));
}

#[test]
fn token_bound_without_output_cap_is_unboundable() {
    let inp = BoundInputs {
        n: 1,
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::OutputText, &inp),
        unbound("output_text", "missing_input")
    );
    let zero_n = BoundInputs {
        output_cap: Some(5),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::OutputText, &zero_n),
        unbound("output_text", "invalid_n")
    );
    let huge = BoundInputs {
        output_cap: Some(u64::MAX),
        n: 2,
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::OutputText, &huge),
        unbound("output_text", "overflow")
    );
}

#[test]
fn image_auto_tier_takes_highest() {
    // The catalog has no `dall-e-3` row with size tiers; this real row prices 1K/2K at 0.15
    // and 4K at 0.30.
    let lowered = entry("fal_ai/fal-ai/nano-banana-pro");
    let inp = BoundInputs {
        image_n: Some(2),
        image_tier: Some(ImageTierBound::Auto),
        ..BoundInputs::default()
    };
    let unit = image_service_unit(&lowered.prices, &inp).unwrap();
    assert_eq!(
        unit,
        ServiceUnit::ImageCount {
            size: ImageSize::new("4K"),
            quality: ImageQuality::new("auto"),
        }
    );
    let count = bound(BoundUnit::ImageCount, &inp).unwrap();
    assert_eq!(count, q(2));
    let usage = Usage {
        service: BTreeMap::from([(unit, count)]),
        ..Usage::default()
    };
    let upper =
        price_upper_bound(&lowered.prices, &lowered.adjustments, &usage, &ctx(AT_PEAK)).unwrap();
    assert_eq!(upper.amount, money("0.60"));
    assert_eq!(
        upper.units,
        BTreeMap::from([(
            Meter::Output(OutputUnit::Image(Some(ImageSize::new("4K")))),
            q(2)
        )])
    );
}

#[test]
fn image_tier_exact_and_undeclared() {
    let lowered = entry("fal_ai/fal-ai/nano-banana-pro");
    let exact = BoundInputs {
        image_tier: Some(ImageTierBound::Exact(
            ImageSize::new("1K"),
            ImageQuality::new("hd"),
        )),
        ..BoundInputs::default()
    };
    assert_eq!(
        image_service_unit(&lowered.prices, &exact),
        Ok(ServiceUnit::ImageCount {
            size: ImageSize::new("1K"),
            quality: ImageQuality::new("hd"),
        })
    );
    assert_eq!(
        image_service_unit(&lowered.prices, &BoundInputs::default()),
        Err(Unboundable {
            unit: "image_count",
            reason: "missing_input"
        })
    );
    let auto = BoundInputs {
        image_tier: Some(ImageTierBound::Auto),
        ..BoundInputs::default()
    };
    // Ruling 118: an entry with no image rate leaves the unit unpriced, refused under every scope.
    let flat = entry("gpt-4o");
    let unpriced = image_service_unit(&flat.prices, &auto).unwrap_err();
    assert_eq!(
        unpriced,
        Unboundable {
            unit: "image_count",
            reason: PRICE_MISSING
        }
    );
    assert!(unpriced.refused_under_every_scope());
}

#[test]
fn image_pixels_multiply_count_and_dimensions() {
    let inp = BoundInputs {
        image_n: Some(2),
        image_pixels: Some((1024, 1792)),
        ..BoundInputs::default()
    };
    assert_eq!(bound(BoundUnit::ImagePixels, &inp), Ok(q(2 * 1024 * 1792)));
    let huge = BoundInputs {
        image_n: Some(u32::MAX),
        image_pixels: Some((u32::MAX, u32::MAX)),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::ImagePixels, &huge),
        unbound("image_pixels", "overflow")
    );
}

#[test]
fn audio_seconds_fall_back_to_bytes_at_8kbps() {
    let from_bytes = BoundInputs {
        audio_bytes: Some(96_000),
        audio_max_seconds: Some(dec("3600")),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::AudioInSeconds, &from_bytes),
        Ok(Quantity::new(dec("96")).unwrap())
    );
    let capped = BoundInputs {
        audio_bytes: Some(8_000_000),
        audio_max_seconds: Some(dec("3600")),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::AudioInSeconds, &capped),
        Ok(Quantity::new(dec("3600")).unwrap())
    );
    let header = BoundInputs {
        audio_seconds: Some(dec("12.5")),
        audio_bytes: Some(8_000_000),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::AudioInSeconds, &header),
        Ok(Quantity::new(dec("12.5")).unwrap())
    );
    let negative = BoundInputs {
        audio_seconds: Some(dec("-1")),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::AudioInSeconds, &negative),
        unbound("audio_in_seconds", "negative")
    );
}

#[test]
fn audio_out_seconds_are_the_audio_read_and_need_its_length() {
    let header = BoundInputs {
        audio_seconds: Some(dec("12.5")),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::AudioOutSeconds, &header),
        Ok(Quantity::new(dec("12.5")).unwrap())
    );
    assert_eq!(
        bound(BoundUnit::AudioOutSeconds, &BoundInputs::default()),
        unbound("audio_out_seconds", "missing_input")
    );
}

#[test]
fn rerank_search_units_ceil_per_hundred() {
    let inp = BoundInputs {
        rerank_documents: Some(250),
        queries: Some(2),
        ..BoundInputs::default()
    };
    assert_eq!(bound(BoundUnit::RerankSearchUnits, &inp), Ok(q(6)));
    assert_eq!(bound(BoundUnit::RerankQueries, &inp), Ok(q(2)));
    assert_eq!(bound(BoundUnit::SearchQueries, &inp), Ok(q(2)));
}

#[test]
fn guardrail_units_ceil() {
    let inp = BoundInputs {
        guardrail_chars: Some(2500),
        guardrail_unit_chars: Some(1000),
        guardrail_checks: Some(3),
        ..BoundInputs::default()
    };
    assert_eq!(bound(BoundUnit::GuardrailUnits, &inp), Ok(q(9)));
    let zero_unit = BoundInputs {
        guardrail_unit_chars: Some(0),
        ..inp
    };
    assert_eq!(
        bound(BoundUnit::GuardrailUnits, &zero_unit),
        unbound("guardrail_units", "zero_unit")
    );
}

#[test]
fn provisioned_streaming_is_unboundable() {
    let streaming = BoundInputs {
        streaming: true,
        provisioned_timeout_seconds: Some(dec("600")),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::ProvisionedSeconds, &streaming),
        unbound("provisioned_seconds", "streaming")
    );
    let buffered = BoundInputs {
        streaming: false,
        ..streaming
    };
    assert_eq!(
        bound(BoundUnit::ProvisionedSeconds, &buffered),
        Ok(Quantity::new(dec("600")).unwrap())
    );
}

#[test]
fn storage_is_not_reserved() {
    assert_eq!(
        bound(BoundUnit::StorageGbDays, &BoundInputs::default()),
        Ok(q(0))
    );
}

#[test]
fn file_search_without_limit_is_unboundable() {
    assert_eq!(
        bound(BoundUnit::FileSearchCalls, &BoundInputs::default()),
        unbound("file_search_calls", "missing_input")
    );
    let inp = BoundInputs {
        file_search_max_calls: Some(4),
        ..BoundInputs::default()
    };
    assert_eq!(bound(BoundUnit::FileSearchCalls, &inp), Ok(q(4)));
}

#[test]
fn declared_inputs_bound_the_remaining_units() {
    let inp = BoundInputs {
        tts_chars: Some(120),
        video_out_seconds: Some(dec("8.5")),
        ocr_pages: Some(3),
        ocr_max_credit_per_page: Some(dec("1.5")),
        training_tokens_times_epochs: Some(3_000),
        text_messages: Some(20),
        sandbox_max_session_seconds: Some(900),
        ..BoundInputs::default()
    };
    let dq = |text| Quantity::new(dec(text)).unwrap();
    assert_eq!(bound(BoundUnit::TtsCharacters, &inp), Ok(q(120)));
    assert_eq!(bound(BoundUnit::VideoOutSeconds, &inp), Ok(dq("8.5")));
    assert_eq!(bound(BoundUnit::OcrPages, &inp), Ok(q(3)));
    assert_eq!(bound(BoundUnit::OcrAnnotationPages, &inp), Ok(q(3)));
    assert_eq!(bound(BoundUnit::OcrCredits, &inp), Ok(dq("4.5")));
    assert_eq!(bound(BoundUnit::TrainingTokens, &inp), Ok(q(3_000)));
    assert_eq!(bound(BoundUnit::TextMessages, &inp), Ok(q(20)));
    assert_eq!(bound(BoundUnit::SandboxSeconds, &inp), Ok(q(900)));
    for fixed in [
        BoundUnit::CodeInterpreterSessions,
        BoundUnit::SandboxSessions,
        BoundUnit::Tasks,
        BoundUnit::Requests,
    ] {
        assert_eq!(bound(fixed, &BoundInputs::default()), Ok(q(1)));
    }
    let overflow = BoundInputs {
        ocr_pages: Some(2),
        ocr_max_credit_per_page: Some(Decimal::MAX),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::OcrCredits, &overflow),
        unbound("ocr_credits", "overflow")
    );
}

#[test]
fn every_undeclared_unit_names_itself() {
    let expected = [
        (BoundUnit::InputUncached, "input_uncached"),
        (BoundUnit::OutputText, "output_text"),
        (BoundUnit::ImageCount, "image_count"),
        (BoundUnit::ImagePixels, "image_pixels"),
        (BoundUnit::AudioInSeconds, "audio_in_seconds"),
        (BoundUnit::TtsCharacters, "tts_characters"),
        (BoundUnit::VideoOutSeconds, "video_out_seconds"),
        (BoundUnit::OcrPages, "ocr_pages"),
        (BoundUnit::OcrAnnotationPages, "ocr_annotation_pages"),
        (BoundUnit::OcrCredits, "ocr_credits"),
        (BoundUnit::SearchQueries, "search_queries"),
        (BoundUnit::RerankQueries, "rerank_queries"),
        (BoundUnit::RerankSearchUnits, "rerank_search_units"),
        (BoundUnit::FileSearchCalls, "file_search_calls"),
        (BoundUnit::TrainingTokens, "training_tokens"),
        (BoundUnit::GuardrailUnits, "guardrail_units"),
        (BoundUnit::TextMessages, "text_messages"),
        (BoundUnit::SandboxSeconds, "sandbox_seconds"),
        (BoundUnit::ProvisionedSeconds, "provisioned_seconds"),
    ];
    for (unit, name) in expected {
        assert_eq!(unit.name(), name);
        assert_eq!(
            bound(unit, &BoundInputs::default()),
            unbound(name, "missing_input"),
            "{name}"
        );
    }
    for (unit, name) in [
        (BoundUnit::StorageGbDays, "storage_gb_days"),
        (
            BoundUnit::CodeInterpreterSessions,
            "code_interpreter_sessions",
        ),
        (BoundUnit::SandboxSessions, "sandbox_sessions"),
        (BoundUnit::Tasks, "tasks"),
        (BoundUnit::Requests, "requests"),
    ] {
        assert_eq!(unit.name(), name);
    }
    for (unit, name) in [
        (BoundUnit::CacheRead, "cache_read"),
        (BoundUnit::CacheReadAudio, "cache_read_audio"),
        (BoundUnit::CacheReadImage, "cache_read_image"),
    ] {
        assert_eq!(unit.name(), name);
        assert_eq!(bound(unit, &BoundInputs::default()), Ok(q(0)), "{name}");
    }
    let input_cap = BoundInputs {
        input_tokens: Some(700),
        ..BoundInputs::default()
    };
    for (unit, name) in [
        (BoundUnit::CacheWrite5m, "cache_write_5m"),
        (BoundUnit::CacheWrite1h, "cache_write_1h"),
        (BoundUnit::CacheWrite12h, "cache_write_12h"),
    ] {
        assert_eq!(unit.name(), name);
        assert_eq!(bound(unit, &input_cap), Ok(q(700)), "{name}");
    }
    let output_cap = BoundInputs {
        output_cap: Some(50),
        n: 2,
        audio_output: true,
        ..BoundInputs::default()
    };
    assert_eq!(bound(BoundUnit::OutputReasoning, &output_cap), Ok(q(100)));
    assert_eq!(bound(BoundUnit::AudioOut, &output_cap), Ok(q(100)));
    assert_eq!(bound(BoundUnit::ImageOut, &output_cap), Ok(q(0)));
    assert_eq!(
        bound(BoundUnit::AudioOut, &BoundInputs::default()),
        Ok(q(0))
    );
    let image_out = BoundInputs {
        image_output: true,
        ..output_cap
    };
    assert_eq!(bound(BoundUnit::ImageOut, &image_out), Ok(q(100)));
    assert_eq!(
        bound(BoundUnit::OutputReasoning, &BoundInputs::default()),
        unbound("output_reasoning", "missing_input")
    );
    // An allowed output modality without an output cap is unboundable under its own unit name.
    let modal_without_cap = BoundInputs {
        n: 1,
        audio_output: true,
        image_output: true,
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::AudioOut, &modal_without_cap),
        unbound("audio_out", "missing_input")
    );
    assert_eq!(
        bound(BoundUnit::ImageOut, &modal_without_cap),
        unbound("image_out", "missing_input")
    );
}

#[test]
fn units_without_a_rule_are_unboundable() {
    for (unit, name) in [
        (BoundUnit::AudioIn, "audio_in"),
        (BoundUnit::ImageIn, "image_in"),
        (BoundUnit::VideoIn, "video_in"),
        (BoundUnit::Citation, "citation"),
        (BoundUnit::VideoInSeconds, "video_in_seconds"),
        (BoundUnit::ComputerUseTokensIn, "computer_use_tokens_in"),
        (BoundUnit::ComputerUseTokensOut, "computer_use_tokens_out"),
        (BoundUnit::DbuTokensIn, "dbu_tokens_in"),
        (BoundUnit::DbuTokensOut, "dbu_tokens_out"),
    ] {
        assert_eq!(unit.name(), name);
        assert_eq!(
            bound(unit, &BoundInputs::default()),
            unbound(name, "no_rule"),
            "{name}"
        );
    }
}

#[test]
fn price_bound_ignores_off_peak() {
    let lowered = entry("deepseek-v4-flash");
    let off_peak = lowered.prices.off_peak().unwrap();
    let at_off_peak: jiff::Timestamp = AT_OFF_PEAK.parse().unwrap();
    assert!(off_peak.schedule().contains(at_off_peak));
    let usage = Usage {
        input_uncached: 1000,
        output_text: 500,
        ..Usage::default()
    };
    let discounted = apply(
        &lowered.prices,
        &lowered.adjustments,
        &usage,
        &ctx(AT_OFF_PEAK),
    )
    .unwrap();
    assert_eq!(discounted.total, money("0.00045"));

    for at in [AT_OFF_PEAK, AT_PEAK] {
        let upper =
            price_upper_bound(&lowered.prices, &lowered.adjustments, &usage, &ctx(at)).unwrap();
        // 1000 x 3e-7 + 500 x 1.2e-6, the non-off-peak rates.
        assert_eq!(upper.amount, money("0.0009"), "{at}");
        assert_eq!(
            upper.units,
            BTreeMap::from([(Meter::TEXT_INPUT, q(1000)), (OUT_TEXT, q(500))])
        );
        assert_eq!(upper.price_version, ctx(at).price_version);
    }

    let json = serde_json::to_value(
        price_upper_bound(&lowered.prices, &lowered.adjustments, &usage, &ctx(AT_PEAK)).unwrap(),
    )
    .unwrap();
    let amount = json["amount"].as_str().unwrap();
    assert_eq!(amount.parse::<Decimal>().unwrap(), dec("0.0009"));
}

const OUT_TEXT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Text));

#[test]
fn price_bound_rejects_missing_price() {
    let lowered = entry("gpt-4o");
    assert!(lowered.prices.off_peak().is_none());
    let usage = Usage {
        audio_in: 10,
        ..Usage::default()
    };
    assert_eq!(
        price_upper_bound(&lowered.prices, &lowered.adjustments, &usage, &ctx(AT_PEAK)),
        Err(Unboundable {
            unit: "input_audio_tokens",
            reason: "price_missing"
        })
    );
}

/// User ruling 2026-12-06: a missing price refuses the call under every scope, budget or not; a
/// refusal for any other reason (an overflow, an output the gateway cannot cap) only under a hard
/// budget.
#[test]
fn a_missing_price_is_refused_under_every_scope_and_other_reasons_only_under_a_hard_budget() {
    let lowered = entry("gpt-4o");
    let usage = Usage {
        audio_in: 10,
        ..Usage::default()
    };
    let missing = price_upper_bound(&lowered.prices, &lowered.adjustments, &usage, &ctx(AT_PEAK))
        .unwrap_err();
    assert_eq!(missing.reason, PRICE_MISSING);
    assert!(missing.refused_under_every_scope(), "{missing:?}");
    for reason in [PRICE_REQUIRED, BOUND_REQUIRED] {
        assert!(
            Unboundable {
                unit: "cost",
                reason
            }
            .refused_under_every_scope()
        );
    }
    for reason in [
        "overflow",
        "output_cap_not_enforced",
        "missing_input",
        "price_missing_x",
    ] {
        assert!(
            !Unboundable {
                unit: "cost",
                reason
            }
            .refused_under_every_scope(),
            "{reason}"
        );
    }
}

/// Of several refusals of one call, the one refused under every scope decides, whatever the order;
/// between two of the same kind the first stands.
#[test]
fn the_stricter_refusal_is_the_one_refused_under_every_scope_in_any_order() {
    let missing = Unboundable {
        unit: "image_units",
        reason: PRICE_MISSING,
    };
    let uncapped = Unboundable {
        unit: "output_text",
        reason: "output_cap_not_enforced",
    };
    let other = Unboundable {
        unit: "batch_input_bounds",
        reason: "missing",
    };
    assert_eq!(Unboundable::stricter(None, uncapped), uncapped);
    assert_eq!(Unboundable::stricter(Some(uncapped), missing), missing);
    assert_eq!(Unboundable::stricter(Some(missing), uncapped), missing);
    assert_eq!(Unboundable::stricter(Some(uncapped), other), uncapped);
    let required = Unboundable {
        unit: "cost",
        reason: PRICE_REQUIRED,
    };
    assert_eq!(Unboundable::stricter(Some(missing), required), missing);
}

#[test]
fn price_bound_overflow_is_unboundable() {
    let lowered = entry("gpt-4o");
    let usage = Usage {
        input_uncached: u64::MAX,
        output_text: u64::MAX,
        cache_read: u64::MAX,
        ..Usage::default()
    };
    // A prompt total beyond u64 range fails in `Usage::prompt_total`.
    assert_eq!(
        price_upper_bound(&lowered.prices, &lowered.adjustments, &usage, &ctx(AT_PEAK)),
        Err(Unboundable {
            unit: "cost",
            reason: "overflow"
        })
    );
}

#[test]
fn image_auto_tier_includes_the_flat_rate() {
    // `aiml/dall-e-3` is priced only by the flat `output_cost_per_image` (0.052).
    let flat = entry("aiml/dall-e-3");
    let auto = BoundInputs {
        image_n: Some(2),
        image_tier: Some(ImageTierBound::Auto),
        ..BoundInputs::default()
    };
    let unit = image_service_unit(&flat.prices, &auto).unwrap();
    assert_eq!(
        unit,
        ServiceUnit::ImageCount {
            size: ImageSize::new("auto"),
            quality: ImageQuality::new("auto"),
        }
    );
    let usage = Usage {
        service: BTreeMap::from([(unit, q(2))]),
        ..Usage::default()
    };
    let upper = price_upper_bound(&flat.prices, &flat.adjustments, &usage, &ctx(AT_PEAK)).unwrap();
    assert_eq!(upper.amount, money("0.104"));

    // Derived from the real sized row (1K/2K 0.15, 4K 0.30) with a dearer flat rate added.
    let both = entry_with(
        "fal_ai/fal-ai/nano-banana-pro",
        "output_cost_per_image",
        serde_json::json!(0.5),
    );
    let unit = image_service_unit(&both.prices, &auto).unwrap();
    let usage = Usage {
        service: BTreeMap::from([(unit, q(2))]),
        ..Usage::default()
    };
    let upper = price_upper_bound(&both.prices, &both.adjustments, &usage, &ctx(AT_PEAK)).unwrap();
    assert_eq!(upper.amount, money("1.0"));
}

fn token_inp(input: u64, cap: u64) -> BoundInputs {
    BoundInputs {
        input_tokens: Some(input),
        output_cap: Some(cap),
        n: 2,
        ..BoundInputs::default()
    }
}

fn token_usage(
    entry: &LoweredEntry,
    inp: &BoundInputs,
    call: &Usage,
) -> Result<Usage, Unboundable> {
    token_bound_usage(&entry.prices, &entry.adjustments, inp, call, &ctx(AT_PEAK))
}

fn standard() -> Usage {
    Usage::default()
}

#[test]
fn token_groups_assign_the_cap_to_the_dearest_member() {
    // Haiku 4.5: the 1h cache write (2e-6) is dearer than uncached input (1e-6).
    let haiku = entry("anthropic.claude-haiku-4-5-20251001-v1:0");
    let usage = token_usage(&haiku, &token_inp(1000, 50), &standard()).unwrap();
    assert_eq!(usage.cache_write_1h, 1000);
    assert_eq!(usage.input_uncached, 0);
    assert_eq!(usage.cache_write_5m, 0);
    assert_eq!(usage.cache_read, 0);
    assert_eq!(usage.output_text, 100);
    assert_eq!(usage.requests, 1);
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    let upper =
        price_upper_bound(&haiku.prices, &haiku.adjustments, &usage, &ctx(AT_PEAK)).unwrap();
    // 1000 x 2e-6 + 100 x 5e-6; the call carries no per-request price.
    assert_eq!(upper.amount, money("0.0025"));

    // Qwen: reasoning (4e-6) is dearer than text (1.2e-6); cache writes tie with input, and the
    // first member (uncached) wins the tie.
    let qwen = entry("dashscope/qwen-plus-2025-04-28");
    let usage = token_usage(&qwen, &token_inp(10, 50), &standard()).unwrap();
    assert_eq!(usage.output_reasoning, 100);
    assert_eq!(usage.output_text, 0);
    assert_eq!(usage.input_uncached, 10);
    assert_eq!(usage.cache_write_12h, 0);
}

#[test]
fn audio_output_joins_the_group_only_when_allowed() {
    // Realtime row: audio output (2.2e-5) is dearer than text (2.64e-6).
    let realtime = entry("azure/eu/gpt-4o-mini-realtime-preview-2024-12-17");
    let text_only = token_usage(&realtime, &token_inp(1, 5), &standard()).unwrap();
    assert_eq!((text_only.output_text, text_only.audio_out), (10, 0));
    let allowed = BoundInputs {
        audio_output: true,
        ..token_inp(1, 5)
    };
    let usage = token_usage(&realtime, &allowed, &standard()).unwrap();
    assert_eq!((usage.output_text, usage.audio_out), (0, 10));
    // Image output is allowed but the row has no image-output price: unboundable.
    let images = BoundInputs {
        image_output: true,
        ..token_inp(1, 5)
    };
    assert_eq!(
        token_usage(&realtime, &images, &standard()),
        Err(Unboundable {
            unit: "output_image_tokens",
            reason: "price_missing"
        })
    );
}

#[test]
fn group_choice_follows_the_calls_service_tier() {
    // Derived from the real realtime row: a priority text-output rate of 1e-4 is dearer than the
    // audio-output rate (2.2e-5, which has no priority price and so bills at standard).
    let derived = entry_with(
        "azure/eu/gpt-4o-mini-realtime-preview-2024-12-17",
        "output_cost_per_token_priority",
        serde_json::json!(0.0001),
    );
    let inp = BoundInputs {
        audio_output: true,
        ..token_inp(1, 5)
    };
    let standard_usage = token_usage(&derived, &inp, &standard()).unwrap();
    assert_eq!(
        (standard_usage.output_text, standard_usage.audio_out),
        (0, 10)
    );
    let priority = Usage {
        service_tier: ServiceTier::Priority,
        ..Usage::default()
    };
    let usage = token_usage(&derived, &inp, &priority).unwrap();
    assert_eq!((usage.output_text, usage.audio_out), (10, 0));
    assert_eq!(usage.service_tier, ServiceTier::Priority);
}

#[test]
fn group_choice_follows_the_prompt_band() {
    // Derived from the real Qwen row (text 1.2e-6, reasoning 4e-6): above 200k prompt tokens the
    // text-output rate becomes 1e-4 while reasoning keeps its base rate.
    let derived = entry_with(
        "dashscope/qwen-plus-2025-04-28",
        "output_cost_per_token_above_200k_tokens",
        serde_json::json!(0.0001),
    );
    let below = token_usage(&derived, &token_inp(200_000, 5), &standard()).unwrap();
    assert_eq!((below.output_text, below.output_reasoning), (0, 10));
    let above = token_usage(&derived, &token_inp(200_001, 5), &standard()).unwrap();
    assert_eq!((above.output_text, above.output_reasoning), (10, 0));
}

#[test]
fn token_groups_reject_missing_facts_and_prices() {
    let none = LoweredEntry {
        prices: Prices::default(),
        ..entry("gpt-4o")
    };
    assert_eq!(
        token_usage(&none, &BoundInputs::default(), &standard()),
        Err(Unboundable {
            unit: "input_uncached",
            reason: "missing_input"
        })
    );
    assert_eq!(
        token_usage(&none, &token_inp(5, 5), &standard()),
        Err(Unboundable {
            unit: "input_text_tokens",
            reason: "price_missing"
        })
    );
    let priced = entry("gpt-4o");
    let no_cap = BoundInputs {
        input_tokens: Some(5),
        ..BoundInputs::default()
    };
    assert_eq!(
        token_usage(&priced, &no_cap, &standard()),
        Err(Unboundable {
            unit: "output_text",
            reason: "missing_input"
        })
    );
    // An empty group needs no price.
    let empty = token_usage(&none, &token_inp(0, 0), &standard()).unwrap();
    assert_eq!(empty.input_uncached + empty.output_text, 0);
    assert_eq!(empty.requests, 1);
    let output_only = BoundInputs {
        n: 1,
        input_tokens: Some(0),
        output_cap: Some(4),
        ..BoundInputs::default()
    };
    assert_eq!(
        token_usage(&none, &output_only, &standard()),
        Err(Unboundable {
            unit: "output_text_tokens",
            reason: "price_missing"
        })
    );
}

#[test]
fn server_tool_calls_follow_the_billing_unit() {
    let tool = |calls| {
        let mut usage = Usage::default();
        usage.server_tool_calls.insert(
            ServerToolKind::WebSearch {
                tier: SearchTier::Low,
            },
            calls,
        );
        usage
    };
    let bounded = |entry: &LoweredEntry, inp: &BoundInputs| {
        let calls = server_tool_calls_bound(&entry.prices, inp)?;
        let usage = tool(u64::try_from(calls.value()).unwrap());
        price_upper_bound(&entry.prices, &entry.adjustments, &usage, &ctx(AT_PEAK))
    };
    let max3 = BoundInputs {
        server_tool_max_calls: Some(3),
        ..BoundInputs::default()
    };

    // Per-query row: the request's maximum, and without one the call is unboundable.
    let per_query = entry("gemini-3-pro-image");
    assert_eq!(bounded(&per_query, &max3).unwrap().amount, money("0.042"));
    assert_eq!(
        bounded(&per_query, &BoundInputs::default()),
        Err(Unboundable {
            unit: "server_tool_calls",
            reason: "missing_input"
        })
    );

    // Derived from the real per-query row with `web_search_billing_unit` set to `per_prompt`: one
    // call per declared tool whatever the request's maximum.
    let per_prompt = entry_with(
        "gemini-3-pro-image",
        "web_search_billing_unit",
        serde_json::json!("per_prompt"),
    );
    for inp in [&max3, &BoundInputs::default()] {
        assert_eq!(bounded(&per_prompt, inp).unwrap().amount, money("0.014"));
    }
    assert_eq!(BoundUnit::ServerToolCalls.name(), "server_tool_calls");
}

#[test]
fn cost_errors_map_to_distinct_reasons() {
    let reason = |error| Unboundable::from(error).reason;
    assert_eq!(reason(CostError::Money(MoneyError::Overflow)), "overflow");
    assert_eq!(reason(CostError::Usage(UsageError::Overflow)), "overflow");
    assert_eq!(reason(CostError::Money(MoneyError::Negative)), "negative");
    assert_eq!(
        reason(CostError::Usage(UsageError::MissingField("x"))),
        "invalid_usage"
    );
    assert_eq!(
        Unboundable::from(CostError::Money(MoneyError::Negative)).unit,
        "cost"
    );
}

#[test]
fn meter_labels_are_static_per_unit_variant() {
    let tokens = [
        TokenKind::Text,
        TokenKind::Audio,
        TokenKind::Image,
        TokenKind::Video,
    ];
    let mut labels: Vec<(Meter, &str)> = vec![
        (Meter::Input(InputUnit::Character), "input_characters"),
        (Meter::Input(InputUnit::Image), "input_images"),
        (Meter::Input(InputUnit::Pixel), "input_pixels"),
        (
            Meter::Input(InputUnit::Query { over_results: None }),
            "input_queries",
        ),
        (Meter::Input(InputUnit::Request), "input_requests"),
        (Meter::Input(InputUnit::Second), "input_seconds"),
        (Meter::Input(InputUnit::TextMessage), "input_text_messages"),
        (Meter::Input(InputUnit::Task), "input_tasks"),
        (Meter::Input(InputUnit::AudioSecond), "input_audio_seconds"),
        (
            Meter::Input(InputUnit::VideoSecond { over_seconds: None }),
            "input_video_seconds",
        ),
        (
            Meter::Output(OutputUnit::ReasoningToken),
            "output_reasoning_tokens",
        ),
        (Meter::Output(OutputUnit::Character), "output_characters"),
        (Meter::Output(OutputUnit::Image(None)), "output_images"),
        (Meter::Output(OutputUnit::Pixel), "output_pixels"),
        (
            Meter::Output(OutputUnit::AudioSecond),
            "output_audio_seconds",
        ),
        (
            Meter::Output(OutputUnit::VideoSecond(None)),
            "output_video_seconds",
        ),
        (Meter::WallClockSecond, "wall_clock_second"),
        (Meter::WebSearch(SearchTier::Low), "web_search"),
        (
            Meter::Guardrail(GuardrailUnitName::new("text_units")),
            "guardrail",
        ),
        (Meter::Storage(StorageKind::VectorStore), "storage"),
    ];
    let by_kind = [
        [
            "input_text_tokens",
            "input_audio_tokens",
            "input_image_tokens",
            "input_video_tokens",
        ],
        [
            "output_text_tokens",
            "output_audio_tokens",
            "output_image_tokens",
            "output_video_tokens",
        ],
        [
            "cache_read_text",
            "cache_read_audio",
            "cache_read_image",
            "cache_read_video",
        ],
        [
            "cache_write_text",
            "cache_write_audio",
            "cache_write_image",
            "cache_write_video",
        ],
    ];
    for (i, kind) in tokens.into_iter().enumerate() {
        labels.push((Meter::Input(InputUnit::Token(kind)), by_kind[0][i]));
        labels.push((Meter::Output(OutputUnit::Token(kind)), by_kind[1][i]));
        labels.push((
            Meter::CacheRead {
                kind,
                mode: CacheReadMode::Implicit,
            },
            by_kind[2][i],
        ));
        labels.push((
            Meter::CacheWrite {
                kind,
                ttl: CacheTtl::Default,
            },
            by_kind[3][i],
        ));
    }
    let features = [
        (Feature::AnnotationPage, "annotation_page"),
        (Feature::CitationToken, "citation_token"),
        (Feature::CodeInterpreterSession, "code_interpreter_session"),
        (
            Feature::GoogleMapsGroundingQuery,
            "google_maps_grounding_query",
        ),
        (Feature::OcrCredit, "ocr_credit"),
        (Feature::OcrPage, "ocr_page"),
        (Feature::BrowserOpen, "browser_open"),
        (Feature::AdditionalResult, "additional_result"),
        (Feature::FileSearchCall, "file_search_call"),
        (Feature::ComputerUseTokenIn, "computer_use_token_in"),
        (Feature::ComputerUseTokenOut, "computer_use_token_out"),
        (Feature::DbuTokenIn, "dbu_token_in"),
        (Feature::DbuTokenOut, "dbu_token_out"),
        (Feature::TrainingToken, "training_token"),
        (Feature::SandboxSecond, "sandbox_second"),
        (Feature::SandboxSession, "sandbox_session"),
    ];
    labels.extend(features.map(|(feature, label)| (Meter::Feature(feature), label)));
    for (meter, label) in labels {
        assert_eq!(meter_label(&meter), label);
    }
}

fn upper(units: &[(Meter, u64)]) -> UpperBound {
    UpperBound {
        amount: money("1"),
        units: units.iter().map(|(m, n)| (m.clone(), q(*n))).collect(),
        price_version: ctx(AT_PEAK).price_version,
    }
}

#[test]
fn exceeds_reports_output_beyond_the_bound() {
    let bound = upper(&[(Meter::TEXT_INPUT, 1000), (OUT_TEXT, 256)]);
    let within = Usage {
        input_uncached: 1000,
        output_text: 256,
        requests: 1,
        ..Usage::default()
    };
    assert!(exceeds(&bound, &within).is_empty());
    let over = Usage {
        output_text: 400,
        ..within
    };
    assert_eq!(exceeds(&bound, &over), vec![OUT_TEXT]);
}

#[test]
fn exceeds_compares_one_cap_per_token_family() {
    // The bound put the whole input cap on a cache write; the upstream split it differently.
    let write_1h = Meter::CacheWrite {
        kind: TokenKind::Text,
        ttl: CacheTtl::OneHour,
    };
    let bound = upper(&[
        (write_1h.clone(), 1000),
        (Meter::Output(OutputUnit::ReasoningToken), 300),
    ]);
    let split = Usage {
        input_uncached: 600,
        cache_read: 300,
        cache_write_1h: 100,
        output_text: 100,
        output_reasoning: 200,
        ..Usage::default()
    };
    assert!(exceeds(&bound, &split).is_empty());
    let over = Usage {
        input_uncached: 601,
        output_text: 101,
        ..split
    };
    let read = Meter::CacheRead {
        kind: TokenKind::Text,
        mode: CacheReadMode::Implicit,
    };
    assert_eq!(
        exceeds(&bound, &over),
        vec![
            Meter::TEXT_INPUT,
            read,
            write_1h,
            OUT_TEXT,
            Meter::Output(OutputUnit::ReasoningToken),
        ]
    );
}

#[test]
fn exceeds_bounds_unnamed_meters_at_zero_and_skips_per_call_counts() {
    let bound = upper(&[(Meter::TEXT_INPUT, 10)]);
    let audio = Usage {
        input_uncached: 10,
        audio_in: 5,
        requests: 3,
        server_tool_calls: [(
            ServerToolKind::WebSearch {
                tier: SearchTier::Low,
            },
            4,
        )]
        .into_iter()
        .collect(),
        ..Usage::default()
    };
    assert_eq!(
        exceeds(&bound, &audio),
        vec![Meter::Input(InputUnit::Token(TokenKind::Audio))]
    );
}

#[test]
fn exceeds_sums_image_and_video_output_across_labels() {
    let image = |size: &str| Meter::Output(OutputUnit::Image(Some(ImageSize::new(size))));
    let bound = upper(&[
        (image("auto"), 2),
        (Meter::Output(OutputUnit::VideoSecond(None)), 8),
    ]);
    let count = |size: &str, n: u64| {
        (
            ServiceUnit::ImageCount {
                size: ImageSize::new(size),
                quality: ImageQuality::new("high"),
            },
            q(n),
        )
    };
    let video = (
        ServiceUnit::VideoOutSeconds {
            resolution: litellm_domain::usage::VideoResolution::new("720p"),
        },
        q(8),
    );
    let within = Usage {
        service: [count("1024x1024", 2), video.clone()].into_iter().collect(),
        ..Usage::default()
    };
    assert!(exceeds(&bound, &within).is_empty());
    let over = Usage {
        service: [count("1024x1024", 2), count("512x512", 1), video]
            .into_iter()
            .collect(),
        ..Usage::default()
    };
    assert_eq!(
        exceeds(&bound, &over),
        vec![image("1024x1024"), image("512x512")]
    );
}

#[test]
fn output_cap_falls_back_from_max_tokens_to_group_default_to_context_capacity() {
    // D-T3: the request's max_tokens wins, then the group default, then the context capacity.
    assert_eq!(output_cap(Some(64), Some(300), Some(16_384)), Ok(64));
    assert_eq!(output_cap(None, Some(300), Some(16_384)), Ok(300));
    assert_eq!(output_cap(None, None, Some(16_384)), Ok(16_384));
    // N2: a known context capacity caps the request's max_tokens and the group default alike.
    assert_eq!(
        output_cap(Some(100_000), Some(300), Some(16_384)),
        Ok(16_384)
    );
    assert_eq!(output_cap(None, Some(20_000), Some(16_384)), Ok(16_384));
    assert_eq!(output_cap(Some(100_000), None, None), Ok(100_000));
    assert_eq!(
        output_cap(None, None, None),
        Err(Unboundable {
            unit: "output_text",
            reason: "missing_input",
        })
    );
}

#[test]
fn estimate_margin_rounds_up_and_rejects_overflow() {
    assert_eq!(apply_estimate_margin(1000, 100), Ok(1100));
    assert_eq!(apply_estimate_margin(1001, 100), Ok(1102));
    assert_eq!(apply_estimate_margin(7, 1), Ok(8));
    assert_eq!(apply_estimate_margin(0, 100), Ok(0));
    assert_eq!(apply_estimate_margin(500, 0), Ok(500));
    assert_eq!(
        apply_estimate_margin(u64::MAX, 1),
        Err(Unboundable {
            unit: "input_uncached",
            reason: "overflow"
        })
    );
}

#[test]
fn the_bound_of_two_phases_adds_amounts_and_units() {
    let first = upper(&[(Meter::TEXT_INPUT, 1000), (OUT_TEXT, 256)]);
    let second = UpperBound {
        amount: money("2.5"),
        ..upper(&[
            (Meter::TEXT_INPUT, 500),
            (Meter::Output(OutputUnit::ReasoningToken), 40),
        ])
    };
    let sum = first.checked_plus(&second).unwrap();
    assert_eq!(sum.amount, money("3.5"));
    assert_eq!(sum.units.get(&Meter::TEXT_INPUT), Some(&q(1500)));
    assert_eq!(sum.units.get(&OUT_TEXT), Some(&q(256)));
    assert_eq!(
        sum.units.get(&Meter::Output(OutputUnit::ReasoningToken)),
        Some(&q(40))
    );
    assert_eq!(sum.price_version, first.price_version);
}

#[test]
fn bounds_priced_under_different_versions_do_not_add() {
    let first = upper(&[(Meter::TEXT_INPUT, 1)]);
    let other = UpperBound {
        price_version: ctx(AT_PEAK).price_version,
        ..upper(&[(Meter::TEXT_INPUT, 1)])
    };
    assert!(first.checked_plus(&other).is_ok());
    let mut changed = other;
    changed.price_version.overrides.0 += 1;
    assert_eq!(
        first.checked_plus(&changed),
        Err(Unboundable {
            unit: "cost",
            reason: "price_version_mismatch"
        })
    );
}

// ---- Price presence before any quantity ([协调方按推荐裁定 2026-12-06：ruling 118]) ----

fn billed() -> BilledUnits {
    BilledUnits::of(&Usage::estimated())
}

fn require(entry: &LoweredEntry, units: &BilledUnits) -> Result<(), Unboundable> {
    require_prices(&entry.prices, &entry.adjustments, units, &ctx(AT_PEAK))
}

#[test]
fn require_prices_passes_the_token_units_a_text_priced_entry_prices_through_its_fallbacks() {
    let priced = entry("gpt-4o");
    assert_eq!(
        require(&priced, &billed().input_tokens().output_tokens()),
        Ok(())
    );
    assert_eq!(require(&priced, &billed()), Ok(()), "nothing billed");
}

#[test]
fn require_prices_refuses_a_unit_the_entry_does_not_price_as_price_missing() {
    let refused = require(
        &entry("gpt-4o"),
        &billed().service(ServiceUnit::TtsCharacters),
    )
    .unwrap_err();
    assert_eq!(
        refused,
        Unboundable {
            unit: "input_characters",
            reason: PRICE_MISSING
        }
    );
    assert!(refused.refused_under_every_scope());
}

#[test]
fn an_entry_without_an_output_rate_is_refused_for_its_price_where_the_quantity_is_unknown() {
    let input_only = lower_entry(
        serde_json::json!({
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 0.000001
        })
        .as_object()
        .unwrap(),
    )
    .unwrap();
    // Without an output cap the quantity check alone answers a reason a soft budget admits.
    assert_eq!(
        bound(BoundUnit::OutputText, &BoundInputs::default()),
        unbound("output_text", "missing_input")
    );
    let refused = require(&input_only, &billed().input_tokens().output_tokens()).unwrap_err();
    assert_eq!(refused.reason, PRICE_MISSING);
    assert!(
        matches!(
            refused.unit,
            "output_text_tokens" | "output_reasoning_tokens"
        ),
        "{refused:?}"
    );
    assert!(refused.refused_under_every_scope());
    assert_eq!(require(&input_only, &billed().input_tokens()), Ok(()));
}

#[test]
fn every_billed_unit_is_refused_as_price_missing_against_an_entry_with_no_price() {
    let none = LoweredEntry {
        prices: Prices::default(),
        ..entry("gpt-4o")
    };
    let units = [
        ServiceUnit::ImageCount {
            size: ImageSize::new("1024x1024"),
            quality: ImageQuality::new("standard"),
        },
        ServiceUnit::ImagePixels,
        ServiceUnit::ImageInCount,
        ServiceUnit::ImageOutPixels,
        ServiceUnit::AudioInSeconds,
        ServiceUnit::AudioOutSeconds,
        ServiceUnit::TtsCharacters,
        ServiceUnit::OcrPages,
        ServiceUnit::OcrAnnotationPages,
        ServiceUnit::OcrCredits,
        ServiceUnit::RerankQueries,
        ServiceUnit::RerankSearchUnits,
        ServiceUnit::TrainingTokens,
        ServiceUnit::Tasks,
    ];
    for unit in units {
        let refused = require(&none, &billed().service(unit.clone())).unwrap_err();
        assert_eq!(refused.reason, PRICE_MISSING, "{unit:?}");
    }
    for (name, tokens) in [
        ("input", billed().input_tokens()),
        ("output", billed().output_tokens()),
        ("image_in", billed().image_in_tokens()),
        ("audio_in", billed().audio_in_tokens()),
    ] {
        let refused = require(&none, &tokens).unwrap_err();
        assert_eq!(refused.reason, PRICE_MISSING, "{name}");
    }
    assert_eq!(require(&none, &billed()), Ok(()), "nothing billed");
}
