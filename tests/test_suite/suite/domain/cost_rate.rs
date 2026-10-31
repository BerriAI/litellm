use std::sync::OnceLock;

use jiff::civil::Weekday;
use litellm_domain::cost::lower::{PriceError, lower_entry};
use litellm_domain::cost::meter::*;
use litellm_domain::cost::price::*;
use litellm_domain::cost::schedule::{Schedule, UtcWindow, Window};
use litellm_domain::money::UnitPrice;
use litellm_domain::usage::VideoResolution;
use rust_decimal::Decimal;
use serde_json::{Map, Number, Value, json};

type Entry = Map<String, Value>;

fn catalog() -> &'static Map<String, Value> {
    static CATALOG: OnceLock<Value> = OnceLock::new();
    CATALOG
        .get_or_init(|| litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap())
        .as_object()
        .unwrap()
}

fn entry(name: &str) -> Entry {
    catalog()[name].as_object().unwrap().clone()
}

fn prices(name: &str) -> Prices {
    lower_entry(&entry(name)).unwrap().prices
}

fn dec(text: &str) -> Decimal {
    Decimal::from_str_exact(text).unwrap()
}

fn per_unit(rate: Option<UnitPrice>) -> Option<Decimal> {
    rate.map(|rate| rate.per_unit())
}

fn at(text: &str) -> jiff::Timestamp {
    text.parse().unwrap()
}

const TEXT_IN: Meter = Meter::TEXT_INPUT;
const TEXT_OUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Text));
const CACHE_READ: Meter = Meter::CacheRead {
    kind: TokenKind::Text,
    mode: CacheReadMode::Implicit,
};
const EXPLICIT_CACHE_READ: Meter = Meter::CacheRead {
    kind: TokenKind::Text,
    mode: CacheReadMode::Explicit,
};
const CACHE_WRITE: Meter = Meter::CacheWrite {
    kind: TokenKind::Text,
    ttl: CacheTtl::Default,
};
const CACHE_WRITE_1H: Meter = Meter::CacheWrite {
    kind: TokenKind::Text,
    ttl: CacheTtl::OneHour,
};
const STD: RateTier = RateTier::Standard;

/// Monday 02:00 UTC: outside the off-peak windows of every row this file reads
/// (`deepseek_flash_off_peak_windows`, `weekday_timezone_entry_lowers_and_evaluates`).
const ON_PEAK: &str = "2026-11-02T02:00:00Z";
const OFF_PEAK: &str = "2026-11-02T05:00:00Z";

/// The on-peak online rate, through the single public lookup `Prices::billed_rate`.
fn online_rate(p: &Prices, meter: &Meter, tier: RateTier, band: Band) -> Option<UnitPrice> {
    p.billed_rate(meter, Channel::Online, tier, band, at(ON_PEAK))
        .map(|found| {
            assert_eq!(found.served, Channel::Online);
            found.price
        })
}

/// The on-peak standard-tier base-band rate on `channel`.
fn channel_rate(p: &Prices, meter: &Meter, channel: Channel) -> Option<ChannelRate> {
    p.billed_rate(meter, channel, STD, Band::Base, at(ON_PEAK))
}

fn over(tokens: u64) -> Band {
    Band::over_prompt_tokens(tokens)
}

// ---------------------------------------------------------------- python reference

fn decimal_of(number: &Number) -> Decimal {
    let text = number.to_string();
    Decimal::from_str_exact(&text)
        .or_else(|_| Decimal::from_scientific(&text))
        .unwrap()
}

fn rate_tier(name: Option<&str>) -> RateTier {
    match name {
        None => RateTier::Standard,
        Some("priority") => RateTier::Priority,
        Some("flex") => RateTier::Flex,
        Some("ultrafast") => RateTier::Ultrafast,
        Some("balanced") => RateTier::Balanced,
        Some(other) => panic!("the reference uses an unknown service tier {other}"),
    }
}

#[test]
fn band_and_rate_match_the_python_reference() {
    let reference = litellm_test_suite::read_json(&litellm_test_suite::fixture_path(
        "cost/price_lookup_reference.json",
    ))
    .unwrap();
    let models = reference["models"].as_array().unwrap();
    let meters = [TEXT_IN, TEXT_OUT, CACHE_WRITE, CACHE_WRITE_1H, CACHE_READ];
    let mut mismatches = Vec::new();
    // Reads at the fixed ON_PEAK instant; if a row ever covers Monday 02:00Z off-peak this
    // needs an off-peak-aware expectation.
    for model in models {
        let mut info = model["info"].as_object().unwrap().clone();
        let provider = if model["inclusive"].as_bool().unwrap() {
            "xai"
        } else {
            "openai"
        };
        info.insert("litellm_provider".to_owned(), json!(provider));
        let prices = lower_entry(&info).unwrap().prices;
        for check in model["checks"].as_array().unwrap() {
            let tier = rate_tier(check[0].as_str());
            let prompt = check[1].as_u64().unwrap();
            let band = prices.band(tier, prompt);
            for (meter, expected) in meters.iter().zip(check[2].as_array().unwrap()) {
                let rust =
                    per_unit(online_rate(&prices, meter, tier, band)).unwrap_or(Decimal::ZERO);
                let python = decimal_of(expected.as_number().unwrap());
                if rust != python {
                    mismatches.push(format!(
                        "{info:?} {tier:?} {prompt} {meter:?}: {rust} vs {python}"
                    ));
                }
            }
        }
    }
    assert!(models.len() > 50);
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

// ---------------------------------------------------------------- band

#[test]
fn band_is_the_highest_floor_the_prompt_passes() {
    let p = prices("gpt-6-astra");
    let floors = |tokens| p.band(STD, tokens);
    assert_eq!(floors(1), Band::Base);
    assert_eq!(floors(272_000), Band::Base);
    assert_eq!(floors(272_001), over(272_000));
    assert_eq!(floors(10_000_000), over(272_000));
}

#[test]
fn xai_band_floor_is_inclusive() {
    let name = "xai/grok-4.20-beta-0309-reasoning";
    let exclusive = {
        let mut e = entry(name);
        e.insert("litellm_provider".to_owned(), json!("openai"));
        lower_entry(&e).unwrap().prices
    };
    let inclusive = prices(name);
    assert_eq!(inclusive.billing().band_edge, BandEdge::Inclusive);
    assert_eq!(inclusive.band(STD, 199_999), Band::Base);
    assert_eq!(inclusive.band(STD, 200_000), over(200_000));
    assert_eq!(exclusive.band(STD, 200_000), Band::Base);
    assert_eq!(exclusive.band(STD, 200_001), over(200_000));
}

#[test]
fn only_online_prompt_band_meters_set_the_band() {
    // image-token input has an `_above_` price in some rows but is not a prompt-band meter
    assert!(TEXT_IN.sets_prompt_band());
    assert!(TEXT_OUT.sets_prompt_band());
    assert!(CACHE_READ.sets_prompt_band());
    assert!(CACHE_WRITE.sets_prompt_band());
    assert!(CACHE_WRITE_1H.sets_prompt_band());
    assert!(!EXPLICIT_CACHE_READ.sets_prompt_band());
    assert!(!Meter::Input(InputUnit::Token(TokenKind::Audio)).sets_prompt_band());
    assert!(!Meter::Output(OutputUnit::ReasoningToken).sets_prompt_band());
}

#[test]
fn band_ignores_other_tiers_and_non_online_channels() {
    let mut e = entry("gpt-6-astra");
    e.insert(
        "input_cost_per_token_above_100k_tokens_flex".to_owned(),
        json!(0.5),
    );
    e.insert(
        "input_cost_per_token_above_50k_tokens_batches".to_owned(),
        json!(0.5),
    );
    let p = lower_entry(&e).unwrap().prices;
    assert_eq!(p.band(STD, 150_000), Band::Base);
    assert_eq!(p.band(RateTier::Flex, 150_000), over(100_000));
    assert_eq!(p.band(RateTier::Flex, 60_000), Band::Base);
}

// ---------------------------------------------------------------- rate fallback

#[test]
fn rate_tries_tier_band_then_standard_band_then_tier_base_then_standard_base() {
    let p = prices("gpt-6-astra");
    let rate = |meter: &Meter, tier, band| per_unit(online_rate(&p, meter, tier, band));
    let band = over(272_000);
    // (tier, band) exists
    assert_eq!(
        rate(&TEXT_IN, RateTier::Priority, band),
        Some(dec("0.00004"))
    );
    assert_eq!(
        rate(&TEXT_OUT, RateTier::Flex, band),
        Some(dec("0.0000375"))
    );
    // no balanced rows at all: (standard, band), then (standard, base)
    assert_eq!(
        rate(&TEXT_IN, RateTier::Balanced, band),
        Some(dec("0.00002"))
    );
    assert_eq!(
        rate(&TEXT_OUT, RateTier::Balanced, Band::Base),
        Some(dec("0.00005"))
    );
    // a band no row has: (tier, base), or (standard, base) for a tier without rows
    assert_eq!(
        rate(&TEXT_IN, RateTier::Priority, over(500_000)),
        Some(dec("0.00002"))
    );
    assert_eq!(
        rate(&TEXT_IN, RateTier::Balanced, over(500_000)),
        Some(dec("0.00001"))
    );
}

#[test]
fn missing_price_without_fallback_stays_none() {
    let p = prices("gpt-6-astra");
    assert_eq!(
        online_rate(&p, &Meter::Output(OutputUnit::Pixel), STD, Band::Base),
        None
    );
    assert_eq!(
        online_rate(&p, &Meter::Feature(Feature::OcrPage), STD, Band::Base),
        None
    );
    // An explicit cache read without its own price bills the regular cache-read price
    // (Python utils.py:1568-1570), so it is not missing.
    assert_eq!(
        per_unit(online_rate(&p, &EXPLICIT_CACHE_READ, STD, Band::Base)),
        Some(dec("0.000001"))
    );
}

#[test]
fn cache_prices_fall_back_to_the_input_price() {
    let p = prices("writer.palmyra-vision-7b");
    let input = per_unit(online_rate(&p, &TEXT_IN, STD, Band::Base));
    assert!(input.is_some());
    assert_eq!(
        per_unit(online_rate(&p, &CACHE_READ, STD, Band::Base)),
        input
    );
    assert_eq!(
        per_unit(online_rate(&p, &CACHE_WRITE, STD, Band::Base)),
        input
    );
    assert_eq!(
        per_unit(online_rate(&p, &CACHE_WRITE_1H, STD, Band::Base)),
        input
    );
}

#[test]
fn long_cache_write_falls_back_to_the_default_write_price() {
    let p = prices("deepseek-flash");
    // the row prices a default write of 0 and no 1h write
    assert_eq!(
        per_unit(online_rate(&p, &CACHE_WRITE_1H, STD, Band::Base)),
        Some(Decimal::ZERO)
    );
}

#[test]
fn fireworks_cache_read_without_a_price_bills_half_the_input_rate() {
    let p = prices("fireworks-ai-4.1b-to-16b");
    assert_eq!(
        p.billing().cache_read_fallback,
        CacheReadFallback::HalfInputRate
    );
    assert_eq!(
        per_unit(online_rate(&p, &CACHE_READ, STD, Band::Base)),
        Some(dec("0.0000001"))
    );
    // cache writes keep the plain input rate
    assert_eq!(
        per_unit(online_rate(&p, &CACHE_WRITE, STD, Band::Base)),
        Some(dec("0.0000002"))
    );
}

// ---------------------------------------------------------------- channels

#[test]
fn channel_rate_prefers_the_channel_price() {
    let p = prices("writer.palmyra-vision-7b");
    let online = online_rate(&p, &TEXT_IN, STD, Band::Base).unwrap();
    let batch = channel_rate(&p, &TEXT_IN, Channel::Batch).unwrap();
    assert_ne!(batch.price, online);
    assert_eq!(batch.served, Channel::Batch);
    let served_online = channel_rate(&p, &TEXT_IN, Channel::Online).unwrap();
    assert_eq!(served_online.price, online);
    assert_eq!(served_online.served, Channel::Online);
}

#[test]
fn channel_without_a_price_falls_back_to_online_and_says_so() {
    let p = prices("fireworks-ai-4.1b-to-16b");
    for channel in [Channel::Batch, Channel::Decisions] {
        let found = channel_rate(&p, &TEXT_IN, channel).unwrap();
        assert_eq!(
            Some(found.price),
            online_rate(&p, &TEXT_IN, STD, Band::Base)
        );
        assert_eq!(found.served, Channel::Online);
    }
    assert_eq!(
        channel_rate(&p, &Meter::Output(OutputUnit::Pixel), Channel::Batch),
        None
    );
}

#[test]
fn channel_cache_fallback_stays_on_the_channel_and_is_not_a_tier_fallback() {
    let mut e = entry("writer.palmyra-vision-7b");
    e.insert("cache_read_input_token_cost".to_owned(), json!(0.00000001));
    let p = lower_entry(&e).unwrap().prices;
    // batch has an input price but no cache-read price: cache read borrows the batch input
    let batch_input = channel_rate(&p, &TEXT_IN, Channel::Batch).unwrap();
    let cache_read = channel_rate(&p, &CACHE_READ, Channel::Batch).unwrap();
    assert_eq!(cache_read, batch_input);
    assert_eq!(cache_read.served, Channel::Batch);
    // while online keeps the explicit price
    assert_eq!(
        per_unit(online_rate(&p, &CACHE_READ, STD, Band::Base)),
        Some(dec("0.00000001"))
    );
}

#[test]
fn missing_reasoning_price_bills_at_the_output_price() {
    let reasoning = Meter::Output(OutputUnit::ReasoningToken);
    let p = prices("gpt-6-astra");
    assert_eq!(
        p.get(&Price::online(reasoning.clone(), When::default())),
        None
    );
    assert_eq!(
        per_unit(online_rate(&p, &reasoning, STD, Band::Base)),
        per_unit(online_rate(&p, &TEXT_OUT, STD, Band::Base))
    );
    // the output price is resolved at the same tier and band
    assert_eq!(
        per_unit(online_rate(
            &p,
            &reasoning,
            RateTier::Priority,
            over(272_000)
        )),
        Some(dec("0.00015"))
    );
    // a row with no output price has no reasoning price either
    assert_eq!(
        online_rate(&prices("assemblyai/best"), &reasoning, STD, Band::Base),
        None
    );
}

#[test]
fn resolution_video_second_falls_back_to_the_resolution_free_price() {
    let video = |resolution: Option<&str>| {
        Meter::Output(OutputUnit::VideoSecond(
            resolution.map(VideoResolution::new),
        ))
    };
    let sora = prices("openai/sora-2");
    assert_eq!(
        per_unit(online_rate(&sora, &video(Some("720p")), STD, Band::Base)),
        Some(dec("0.1"))
    );
    // an exact resolution price wins over the resolution-free one
    let wan = prices("dashscope/wan3.0-video");
    assert_eq!(
        per_unit(online_rate(&wan, &video(Some("720p")), STD, Band::Base)),
        Some(dec("0.082513"))
    );
    // a resolution the row does not price falls to the resolution-free price
    assert_eq!(
        per_unit(online_rate(&wan, &video(Some("4k")), STD, Band::Base)),
        Some(dec("0.165025"))
    );
    // a row with only audio seconds has no video price at all
    assert_eq!(
        online_rate(
            &prices("azure/gpt-4o-mini-tts"),
            &video(Some("720p")),
            STD,
            Band::Base
        ),
        None
    );
}

#[rstest::rstest]
#[case("2026-11-02T02:00:00Z", false)]
#[case("2026-11-02T05:00:00Z", true)]
#[case("2026-11-02T04:00:00Z", true)]
#[case("2026-11-02T06:00:00Z", false)]
#[case("2026-11-02T10:00:00Z", true)]
#[case("2026-11-03T00:59:59Z", true)]
#[case("2026-11-03T01:00:00Z", false)]
#[case("2026-11-07T12:00:00Z", true)]
fn deepseek_flash_off_peak_windows(#[case] when: &str, #[case] off_peak: bool) {
    let p = prices("deepseek-flash");
    assert_eq!(
        p.off_peak().unwrap().schedule().contains(at(when)),
        off_peak
    );
}

#[test]
fn billed_rate_replaces_online_rates_only_inside_the_off_peak_window() {
    let p = prices("deepseek-flash");
    let reasoning = Meter::Output(OutputUnit::ReasoningToken);
    let online = |meter: &Meter, when: &str| {
        p.billed_rate(meter, Channel::Online, STD, Band::Base, at(when))
            .map(|found| {
                assert_eq!(found.served, Channel::Online);
                found.price.per_unit()
            })
    };
    // inside the window the off-peak price replaces the online rate
    assert_eq!(online(&TEXT_IN, OFF_PEAK), Some(dec("0.00000015")));
    assert_eq!(online(&TEXT_OUT, OFF_PEAK), Some(dec("0.0000006")));
    assert_eq!(online(&CACHE_READ, OFF_PEAK), Some(dec("0.000000003")));
    // outside it the regular rate applies
    assert_eq!(online(&TEXT_IN, ON_PEAK), Some(dec("0.0000003")));
    assert_eq!(online(&TEXT_OUT, ON_PEAK), Some(dec("0.0000012")));
    assert_eq!(online(&CACHE_READ, ON_PEAK), Some(dec("0.000000006")));
    // a meter without an off-peak price keeps its regular rate inside the window
    assert_eq!(online(&CACHE_WRITE, OFF_PEAK), Some(Decimal::ZERO));
    // a meter that borrows another meter's price borrows its off-peak rate
    assert_eq!(online(&reasoning, OFF_PEAK), Some(dec("0.0000006")));
    assert_eq!(online(&reasoning, ON_PEAK), Some(dec("0.0000012")));
    assert_eq!(
        online(&EXPLICIT_CACHE_READ, OFF_PEAK),
        Some(dec("0.000000003"))
    );
    // a row without an off-peak block bills the same rate at any time
    let astra = prices("gpt-6-astra");
    let astra_at =
        |when: &str| astra.billed_rate(&TEXT_IN, Channel::Online, STD, Band::Base, at(when));
    assert_eq!(astra_at(OFF_PEAK), astra_at(ON_PEAK));
    assert!(astra_at(ON_PEAK).is_some());
}

#[test]
fn billed_rate_off_peak_never_replaces_a_channel_price() {
    let p = prices("deepseek-flash");
    // a channel without a price falls back to the off-peak online rate and says so
    for channel in [Channel::Batch, Channel::Decisions] {
        let found = p
            .billed_rate(&TEXT_IN, channel, STD, Band::Base, at(OFF_PEAK))
            .unwrap();
        assert_eq!(found.price.per_unit(), dec("0.00000015"));
        assert_eq!(found.served, Channel::Online);
    }
    // an exact batch price is billed as is, inside the window or not
    let mut e = entry("deepseek-flash");
    e.insert("input_cost_per_token_batches".to_owned(), json!(0.0000001));
    let batched = lower_entry(&e).unwrap().prices;
    for when in [OFF_PEAK, ON_PEAK] {
        let found = batched
            .billed_rate(&TEXT_IN, Channel::Batch, STD, Band::Base, at(when))
            .unwrap();
        assert_eq!(found.price.per_unit(), dec("0.0000001"));
        assert_eq!(found.served, Channel::Batch);
    }
}

#[test]
fn weekday_timezone_entry_lowers_and_evaluates() {
    let p = prices("tencent/deepseek-v4-pro-0813");
    let schedule = p.off_peak().unwrap().schedule();
    // Sunday 16:30 UTC is Monday 00:30 in Shanghai
    assert!(schedule.contains(at("2026-11-08T16:30:00Z")));
    assert!(!schedule.contains(at("2026-11-09T02:00:00Z")));
}

fn all_day(days: &[Weekday], zone: Option<&str>) -> Schedule {
    Schedule {
        windows: vec![Window {
            hours: vec![UtcWindow::parse("00:00-00:00").unwrap()],
            weekdays: Some(days.to_vec()),
        }],
        weekday_timezone: zone.map(|name| jiff::tz::TimeZone::get(name).unwrap()),
    }
}

#[test]
fn weekdays_are_read_on_the_weekday_timezone_calendar() {
    let monday = all_day(&[Weekday::Monday], Some("Asia/Shanghai"));
    assert!(monday.contains(at("2026-11-08T16:30:00Z")));
    assert!(!monday.contains(at("2026-11-09T16:30:00Z")));
    let utc_monday = all_day(&[Weekday::Monday], None);
    assert!(!utc_monday.contains(at("2026-11-08T16:30:00Z")));
    assert!(utc_monday.contains(at("2026-11-09T16:30:00Z")));
}

#[rstest::rstest]
#[case(Weekday::Monday, "2026-11-02T12:00:00Z")]
#[case(Weekday::Tuesday, "2026-11-03T12:00:00Z")]
#[case(Weekday::Wednesday, "2026-11-04T12:00:00Z")]
#[case(Weekday::Thursday, "2026-11-05T12:00:00Z")]
#[case(Weekday::Friday, "2026-11-06T12:00:00Z")]
#[case(Weekday::Saturday, "2026-11-07T12:00:00Z")]
#[case(Weekday::Sunday, "2026-11-08T12:00:00Z")]
fn each_weekday_matches_only_its_own_day(#[case] day: Weekday, #[case] when: &str) {
    let schedule = all_day(&[day], None);
    assert!(schedule.contains(at(when)));
    let next_day = at(when) + jiff::SignedDuration::from_hours(24);
    assert!(!schedule.contains(next_day));
}

#[test]
fn hour_windows_have_inclusive_start_and_exclusive_end() {
    let window = |text| Schedule {
        windows: vec![Window {
            hours: vec![UtcWindow::parse(text).unwrap()],
            weekdays: None,
        }],
        weekday_timezone: None,
    };
    let day = window("04:00-06:00");
    assert!(!day.contains(at("2026-11-02T03:59:59Z")));
    assert!(day.contains(at("2026-11-02T04:00:00Z")));
    assert!(day.contains(at("2026-11-02T05:59:59Z")));
    assert!(!day.contains(at("2026-11-02T06:00:00Z")));
    let wrapping = window("22:00-02:00");
    assert!(wrapping.contains(at("2026-11-02T22:00:00Z")));
    assert!(wrapping.contains(at("2026-11-02T23:59:59Z")));
    assert!(wrapping.contains(at("2026-11-03T00:00:00Z")));
    assert!(wrapping.contains(at("2026-11-03T01:59:59Z")));
    assert!(!wrapping.contains(at("2026-11-03T02:00:00Z")));
    assert!(!wrapping.contains(at("2026-11-02T21:59:59Z")));
    let whole_day = window("08:00-08:00");
    assert!(whole_day.contains(at("2026-11-02T07:59:59Z")));
    assert!(whole_day.contains(at("2026-11-02T08:00:00Z")));
}

#[test]
fn any_listed_window_or_hour_range_counts() {
    let schedule = Schedule {
        windows: vec![
            Window {
                hours: vec![UtcWindow::parse("01:00-02:00").unwrap()],
                weekdays: Some(vec![Weekday::Monday]),
            },
            Window {
                hours: vec![
                    UtcWindow::parse("05:00-06:00").unwrap(),
                    UtcWindow::parse("07:00-08:00").unwrap(),
                ],
                weekdays: None,
            },
        ],
        weekday_timezone: None,
    };
    assert!(schedule.contains(at("2026-11-02T01:30:00Z")));
    assert!(!schedule.contains(at("2026-11-03T01:30:00Z")));
    assert!(schedule.contains(at("2026-11-03T07:30:00Z")));
    assert!(!schedule.contains(at("2026-11-03T06:30:00Z")));
}

// ---------------------------------------------------------------- carried Task 15 items

#[test]
fn null_valued_band_key_does_not_block_a_token_range_ladder() {
    let mut with_null = entry("dashscope/qwen-flash");
    with_null.insert(
        "input_cost_per_token_above_128k_tokens".to_owned(),
        Value::Null,
    );
    assert!(lower_entry(&with_null).is_ok());
    let mut with_price = entry("dashscope/qwen-flash");
    with_price.insert(
        "input_cost_per_token_above_128k_tokens".to_owned(),
        json!(0.1),
    );
    assert_eq!(
        lower_entry(&with_price),
        Err(PriceError::InvalidShape {
            field: "input_cost_per_token_above_128k_tokens".to_owned()
        })
    );
}

#[test]
fn adjustments_enforce_the_multiplier_floor() {
    let field = "regional_endpoint_uplift_multiplier".to_owned();
    assert_eq!(
        Adjustments::new(&[(Uplift::NonGlobalEndpoint, dec("0.9"))]),
        Err(PriceError::InvalidNumber { field })
    );
    let eu = Uplift::Residency(Residency::Eu);
    let ok = Adjustments::new(&[
        (eu.clone(), Decimal::ONE),
        (Uplift::NonGlobalEndpoint, dec("1.1")),
    ])
    .unwrap();
    assert_eq!(ok.get(&eu), Some(Decimal::ONE));
    assert_eq!(ok.get(&Uplift::NonGlobalEndpoint), Some(dec("1.1")));
    let us = Uplift::Residency(Residency::Us);
    assert_eq!(
        Adjustments::new(&[(us, dec("0.5"))]),
        Err(PriceError::InvalidNumber {
            field: "regional_processing_uplift_multiplier_us".to_owned()
        })
    );
    assert_eq!(
        Adjustments::new(&[(eu, dec("0"))]),
        Err(PriceError::InvalidNumber {
            field: "regional_processing_uplift_multiplier_eu".to_owned()
        })
    );
}

#[test]
fn wall_clock_price_on_a_mode_that_never_bills_by_clock_is_an_error() {
    let name = "bedrock/*/1-month-commitment/cohere.command-light-text-v14";
    assert!(lower_entry(&entry(name)).is_ok());
    let mut e = entry(name);
    e.insert("mode".to_owned(), json!("image_generation"));
    assert_eq!(
        lower_entry(&e),
        Err(PriceError::UnbilledPrice {
            field: "cost_per_second".to_owned()
        })
    );
    // the same price under a tier suffix is just as unbilled
    let mut tiered = entry("deepseek-flash");
    tiered.insert("mode".to_owned(), json!("rerank"));
    tiered.insert("cost_per_second_flex".to_owned(), json!(0.01));
    assert_eq!(
        lower_entry(&tiered),
        Err(PriceError::UnbilledPrice {
            field: "cost_per_second_flex".to_owned()
        })
    );
    // other modes that never bill by clock are fine without the price
    let mut no_price = entry("deepseek-flash");
    no_price.insert("mode".to_owned(), json!("rerank"));
    assert!(lower_entry(&no_price).is_ok());
}

#[test]
fn output_seconds_split_audio_from_video_by_mode() {
    let audio = Meter::Output(OutputUnit::AudioSecond);
    let video = |resolution: Option<&str>| {
        Meter::Output(OutputUnit::VideoSecond(
            resolution.map(VideoResolution::new),
        ))
    };
    let tts = prices("azure/gpt-4o-mini-tts");
    assert_eq!(
        per_unit(online_rate(&tts, &audio, STD, Band::Base)),
        Some(dec("0.00025"))
    );
    assert_eq!(online_rate(&tts, &video(None), STD, Band::Base), None);
    let stt = prices("assemblyai/best");
    assert_eq!(
        per_unit(online_rate(&stt, &audio, STD, Band::Base)),
        Some(Decimal::ZERO)
    );
    let wan = prices("dashscope/wan3.0-video");
    assert_eq!(online_rate(&wan, &audio, STD, Band::Base), None);
    assert_eq!(
        per_unit(online_rate(&wan, &video(None), STD, Band::Base)),
        Some(dec("0.165025"))
    );
    assert_eq!(
        per_unit(online_rate(&wan, &video(Some("480p")), STD, Band::Base)),
        Some(dec("0.041256"))
    );
    assert_eq!(
        per_unit(online_rate(&wan, &video(Some("1080p")), STD, Band::Base)),
        Some(dec("0.165025"))
    );
}

#[test]
fn video_per_second_and_resolution_free_output_second_are_one_meter() {
    let video = Meter::Output(OutputUnit::VideoSecond(None));
    let sora = prices("openai/sora-2");
    assert_eq!(
        per_unit(online_rate(&sora, &video, STD, Band::Base)),
        Some(dec("0.1"))
    );
    let mut same = entry("openai/sora-2");
    same.insert("output_cost_per_second".to_owned(), json!(0.1));
    assert!(lower_entry(&same).is_ok());
    let mut conflicting = entry("openai/sora-2");
    conflicting.insert("output_cost_per_second".to_owned(), json!(0.2));
    assert!(matches!(
        lower_entry(&conflicting),
        Err(PriceError::ConflictingPrice { .. })
    ));
}

#[test]
fn output_second_on_a_mode_that_is_neither_audio_nor_video_is_an_error() {
    let mut e = entry("azure/gpt-4o-mini-tts");
    e.insert("mode".to_owned(), json!("chat"));
    assert_eq!(
        lower_entry(&e),
        Err(PriceError::InvalidShape {
            field: "output_cost_per_second".to_owned()
        })
    );
    let mut no_mode = entry("azure/gpt-4o-mini-tts");
    no_mode.remove("mode");
    assert!(lower_entry(&no_mode).is_err());
}

#[test]
fn off_peak_rates_map_every_text_meter_to_its_own_slot() {
    let price = |text: &str| UnitPrice::new(dec(text)).unwrap();
    let reasoning = Meter::Output(OutputUnit::ReasoningToken);
    let slots = [
        (TEXT_IN, "0.1"),
        (TEXT_OUT, "0.2"),
        (CACHE_READ, "0.3"),
        (EXPLICIT_CACHE_READ, "0.4"),
        (CACHE_WRITE, "0.5"),
        (reasoning.clone(), "0.6"),
    ];
    let mut rates = OffPeakRates::default();
    for (meter, text) in &slots {
        assert!(rates.set(meter, price(text)));
    }
    let every_slot = OffPeakRates {
        input: Some(price("0.1")),
        output: Some(price("0.2")),
        cache_read: Some(price("0.3")),
        explicit_cache_read: Some(price("0.4")),
        cache_write: Some(price("0.5")),
        reasoning: Some(price("0.6")),
    };
    assert_eq!(rates, every_slot);
    // meters without a slot are not settable and leave the rates unchanged
    for meter in [
        CACHE_WRITE_1H,
        Meter::Input(InputUnit::Token(TokenKind::Audio)),
    ] {
        assert!(!rates.set(&meter, price("9")));
    }
    assert_eq!(rates, every_slot);
}

#[test]
fn adjustments_reject_a_duplicate_uplift() {
    assert_eq!(
        Adjustments::new(&[
            (Uplift::NonGlobalEndpoint, dec("1.1")),
            (Uplift::NonGlobalEndpoint, dec("1.2")),
        ]),
        Err(PriceError::ConflictingPrice {
            field: "regional_endpoint_uplift_multiplier".to_owned()
        })
    );
}
