use std::collections::BTreeMap;

use litellm_domain::cost::apply::apply;
use litellm_domain::cost::bound::{
    BoundInputs, BoundUnit, ImageTierBound, Unboundable, image_service_unit, meter_label,
    price_upper_bound, unit_upper_bound,
};
use litellm_domain::cost::meter::{
    CacheReadMode, CacheTtl, Feature, InputUnit, Meter, OutputUnit, TokenKind,
};
use litellm_domain::money::Quantity;
use litellm_domain::usage::{
    GuardrailUnitName, ImageQuality, ImageSize, SearchTier, ServiceUnit, StorageKind, Usage,
};
use rust_decimal::Decimal;

use super::cost_apply::{ctx, dec, entry, money};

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
    assert_eq!(bound(BoundUnit::InputTokens, &inp), Ok(q(1000)));
    assert_eq!(bound(BoundUnit::OutputTokens, &inp), Ok(q(768)));
}

#[test]
fn token_bound_without_output_cap_is_unboundable() {
    let inp = BoundInputs {
        n: 1,
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::OutputTokens, &inp),
        unbound("output_text", "missing_input")
    );
    let zero_n = BoundInputs {
        output_cap: Some(5),
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::OutputTokens, &zero_n),
        unbound("output_text", "invalid_n")
    );
    let huge = BoundInputs {
        output_cap: Some(u64::MAX),
        n: 2,
        ..BoundInputs::default()
    };
    assert_eq!(
        bound(BoundUnit::OutputTokens, &huge),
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
    let flat = entry("gpt-4o");
    assert_eq!(
        image_service_unit(&flat.prices, &auto),
        Err(Unboundable {
            unit: "image_count",
            reason: "no_image_tier"
        })
    );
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
        (BoundUnit::InputTokens, "input_uncached"),
        (BoundUnit::OutputTokens, "output_text"),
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
        (BoundUnit::Requests, "requests"),
    ] {
        assert_eq!(unit.name(), name);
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
            unit: "input",
            reason: "price_missing"
        })
    );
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
fn meter_labels_cover_every_family() {
    let labels = [
        (Meter::TEXT_INPUT, "input"),
        (OUT_TEXT, "output"),
        (
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Implicit,
            },
            "cache_read",
        ),
        (
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::Default,
            },
            "cache_write",
        ),
        (Meter::Feature(Feature::OcrPage), "feature"),
        (Meter::WallClockSecond, "wall_clock_second"),
        (Meter::WebSearch(SearchTier::Low), "web_search"),
        (
            Meter::Guardrail(GuardrailUnitName::new("text_units")),
            "guardrail",
        ),
        (Meter::Storage(StorageKind::VectorStore), "storage"),
        (Meter::Input(InputUnit::Request), "input"),
    ];
    for (meter, label) in labels {
        assert_eq!(meter_label(&meter), label);
    }
}
