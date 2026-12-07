use std::time::Duration;

use crate::call::CallContext;
use crate::money::{Multiplier, Usd};
use crate::price::{Adjustments, InputUnit, Meter, OutputUnit, Prices, TokenKind};
use crate::priced::{Line, Outcome, Priced, Quantity, Side};
use crate::quote::Quote;
use crate::usage::{DurationMeter, Usage};

/// Prices one online call from its prompt and completion tokens, prompt characters, input images,
/// input audio and video time and queries. No other field of `usage` is read. Each side is summed
/// in a fixed order so the totals match the Python calculator it replaced to the last bit
pub fn calculate(
    prices: &Prices,
    adjustments: &Adjustments,
    usage: &Usage,
    call: &CallContext,
) -> Outcome {
    let quote = prices.quote(call, usage.prompt_tokens);
    let uplifts: Vec<Multiplier> = adjustments.for_call(call).collect();
    let prompt = Billed::new(
        &quote,
        Side::Prompt,
        prompt_charges(&quote, usage),
        &uplifts,
    );
    let completion = Billed::new(
        &quote,
        Side::Completion,
        completion_charges(usage),
        &uplifts,
    );
    let lines: Vec<Line> = prompt.lines.into_iter().chain(completion.lines).collect();
    let missing: Vec<Meter> = prompt
        .missing
        .into_iter()
        .chain(completion.missing)
        .collect();
    if lines.is_empty() && !missing.is_empty() {
        return Outcome::Unpriced { missing };
    }
    Outcome::Priced(Priced {
        lines,
        missing,
        prompt: prompt.total,
        completion: completion.total,
    })
}

type Charge = (Meter, Quantity);

/// The prompt-side charges, grouped the way Python adds them: the cache reads and the cache writes
/// are each summed on their own before joining the total
fn prompt_charges(quote: &Quote<'_>, usage: &Usage) -> Vec<Vec<Charge>> {
    let input = |kind: TokenKind| usage.tokens.input.get(&kind).copied().unwrap_or(0);
    let lasted = |meter: DurationMeter| usage.durations.get(&meter).copied().unwrap_or_default();
    let unit = |unit: InputUnit| Meter::Input(unit);
    let tokens_unless = |kind: TokenKind, billed_by: InputUnit, used: bool| {
        let replaced = used && quote.rate(&unit(billed_by)).is_some();
        let tokens = if replaced { 0 } else { input(kind) };
        vec![(unit(InputUnit::Token(kind)), Quantity::Count(tokens))]
    };
    let video = lasted(DurationMeter::InputVideo);
    let audio = lasted(DurationMeter::InputAudio);
    let video_second = InputUnit::VideoSecond { over_seconds: None };
    vec![
        tokens_unless(
            TokenKind::Text,
            InputUnit::Character,
            usage.characters.prompt > 0,
        ),
        usage
            .tokens
            .cache_read
            .iter()
            .map(|(&(kind, mode), &tokens)| {
                (Meter::CacheRead { kind, mode }, Quantity::Count(tokens))
            })
            .collect(),
        tokens_unless(TokenKind::Audio, InputUnit::AudioSecond, !audio.is_zero()),
        tokens_unless(TokenKind::Image, InputUnit::Image, usage.images.input > 0),
        tokens_unless(TokenKind::Video, video_second, !video.is_zero()),
        usage
            .tokens
            .cache_write
            .iter()
            .map(|(&(kind, ttl), &tokens)| {
                (Meter::CacheWrite { kind, ttl }, Quantity::Count(tokens))
            })
            .collect(),
        vec![(
            unit(InputUnit::Character),
            Quantity::Count(usage.characters.prompt),
        )],
        vec![(unit(InputUnit::Image), Quantity::Count(usage.images.input))],
        vec![(unit(video_second), Quantity::Duration(video))],
        vec![(unit(InputUnit::AudioSecond), Quantity::Duration(audio))],
        vec![(
            unit(InputUnit::Query { over_results: None }),
            Quantity::Count(usage.search.queries),
        )],
    ]
}

fn completion_charges(usage: &Usage) -> Vec<Vec<Charge>> {
    let output = |kind: TokenKind| {
        let tokens = usage.tokens.output.get(&kind).copied().unwrap_or(0);
        vec![(
            Meter::Output(OutputUnit::Token(kind)),
            Quantity::Count(tokens),
        )]
    };
    vec![
        output(TokenKind::Text),
        output(TokenKind::Audio),
        vec![(Meter::REASONING, Quantity::Count(usage.tokens.reasoning))],
        output(TokenKind::Image),
        output(TokenKind::Video),
    ]
}

struct Billed {
    lines: Vec<Line>,
    missing: Vec<Meter>,
    total: Usd,
}

impl Billed {
    fn new(
        quote: &Quote<'_>,
        side: Side,
        groups: Vec<Vec<Charge>>,
        uplifts: &[Multiplier],
    ) -> Self {
        let uplifted = |amount: Usd| {
            uplifts
                .iter()
                .fold(amount, |amount, uplift| amount * *uplift)
        };
        let priced: Vec<Vec<Result<Line, Meter>>> = groups
            .into_iter()
            .map(|group| {
                group
                    .into_iter()
                    .filter(|(_, quantity)| !is_zero(*quantity))
                    .map(|(meter, quantity)| match quote.rate(&meter) {
                        Some(rate) => Ok(Line {
                            meter,
                            quantity,
                            unit_price: rate.unit_price,
                            amount: rate.unit_price * quantity,
                            fallback_from: rate.fallback_from,
                            side,
                        }),
                        None => Err(meter),
                    })
                    .collect()
            })
            .collect();
        let total = priced
            .iter()
            .map(|group| group.iter().flatten().map(|line| line.amount).sum::<Usd>())
            .sum();
        let (lines, missing): (Vec<_>, Vec<_>) =
            priced.into_iter().flatten().partition(Result::is_ok);
        Self {
            lines: lines
                .into_iter()
                .flatten()
                .map(|line| Line {
                    amount: uplifted(line.amount),
                    ..line
                })
                .collect(),
            missing: missing.into_iter().filter_map(Result::err).collect(),
            total: uplifted(total),
        }
    }
}

fn is_zero(quantity: Quantity) -> bool {
    match quantity {
        Quantity::Count(units) => units == 0,
        Quantity::Duration(duration) => duration == Duration::ZERO,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rstest::rstest;

    use super::*;
    use crate::call::{CompletionWindow, InferenceGeo, Speed};
    use crate::money::{DiscountMultiplier, UnitPrice};
    use crate::price::{
        Billing, CacheReadMode, CacheTtl, Channel, OffPeakRates, Residency, ServiceTier,
        ServiceTier::Standard, Uplift,
    };
    use crate::testing::{
        AUDIO_INPUT, BASE, CACHE_WRITE_HOUR, call, off_peak_all_day, over, prices, prices_with,
        tier_call,
    };
    use crate::usage::{Characters, Images, Search, Tokens};

    const INPUT: Meter = Meter::TEXT_INPUT;
    const OUTPUT: Meter = Meter::TEXT_OUTPUT;
    const CHARACTER: Meter = Meter::Input(InputUnit::Character);

    fn text(prompt_tokens: u64, input: u64, output: u64) -> Usage {
        Usage {
            prompt_tokens,
            tokens: Tokens {
                input: BTreeMap::from([(TokenKind::Text, input)]),
                output: BTreeMap::from([(TokenKind::Text, output)]),
                ..Tokens::default()
            },
            ..Usage::default()
        }
    }

    fn priced(prices: &Prices, usage: &Usage) -> Priced {
        priced_with(prices, &Adjustments::default(), usage, &call())
    }

    fn priced_with(
        prices: &Prices,
        adjustments: &Adjustments,
        usage: &Usage,
        call: &CallContext,
    ) -> Priced {
        match calculate(prices, adjustments, usage, call) {
            Outcome::Priced(priced) => priced,
            Outcome::Unpriced { missing } => panic!("unpriced, missing {missing:?}"),
        }
    }

    fn sides(priced: &Priced) -> (f64, f64) {
        (priced.prompt.get(), priced.completion.get())
    }

    fn billed(priced: &Priced) -> Vec<(Meter, f64)> {
        priced
            .lines
            .iter()
            .map(|line| (line.meter.clone(), line.amount.get()))
            .collect()
    }

    #[rstest]
    fn each_side_is_its_tokens_times_its_rate() {
        let prices = prices(&[(INPUT, Standard, BASE, 0.25), (OUTPUT, Standard, BASE, 2.0)]);
        let priced = priced(&prices, &text(100, 100, 10));

        assert_eq!(sides(&priced), (25.0, 20.0));
        assert_eq!(priced.total().get(), 45.0);
        assert_eq!(billed(&priced), [(INPUT, 25.0), (OUTPUT, 20.0)]);
        assert!(priced.missing.is_empty());
    }

    #[rstest]
    fn the_prompt_size_picks_the_band_for_every_token_of_the_call() {
        let prices = prices(&[
            (INPUT, Standard, BASE, 1.0),
            (INPUT, Standard, over(200), 2.0),
            (OUTPUT, Standard, BASE, 4.0),
            (OUTPUT, Standard, over(200), 8.0),
        ]);
        assert_eq!(sides(&priced(&prices, &text(200, 200, 10))), (200.0, 40.0));
        assert_eq!(sides(&priced(&prices, &text(201, 201, 10))), (402.0, 80.0));
    }

    #[rstest]
    fn cache_reads_and_writes_bill_by_modality_mode_and_lifetime() {
        let cached_audio = Meter::CacheRead {
            kind: TokenKind::Audio,
            mode: CacheReadMode::Implicit,
        };
        let prices = prices(&[
            (INPUT, Standard, BASE, 1.0),
            (Meter::CACHE_READ, Standard, BASE, 0.125),
            (cached_audio.clone(), Standard, BASE, 0.5),
            (Meter::CACHE_WRITE, Standard, BASE, 1.25),
            (CACHE_WRITE_HOUR, Standard, BASE, 2.0),
        ]);
        let usage = Usage {
            prompt_tokens: 1_000,
            tokens: Tokens {
                input: BTreeMap::from([(TokenKind::Text, 100)]),
                cache_read: BTreeMap::from([
                    ((TokenKind::Text, CacheReadMode::Implicit), 800),
                    ((TokenKind::Audio, CacheReadMode::Implicit), 16),
                    ((TokenKind::Image, CacheReadMode::Implicit), 8),
                ]),
                cache_write: BTreeMap::from([
                    ((TokenKind::Text, CacheTtl::Default), 40),
                    ((TokenKind::Text, CacheTtl::OneHour), 20),
                    ((TokenKind::Text, CacheTtl::TwelveHours), 4),
                ]),
                ..Tokens::default()
            },
            ..Usage::default()
        };
        let priced = priced(&prices, &usage);

        assert_eq!(
            billed(&priced),
            [
                (INPUT, 100.0),
                (Meter::CACHE_READ, 100.0),
                (cached_audio, 8.0),
                (
                    Meter::CacheRead {
                        kind: TokenKind::Image,
                        mode: CacheReadMode::Implicit
                    },
                    1.0
                ),
                (Meter::CACHE_WRITE, 50.0),
                (CACHE_WRITE_HOUR, 40.0),
                (
                    Meter::CacheWrite {
                        kind: TokenKind::Text,
                        ttl: CacheTtl::TwelveHours
                    },
                    5.0
                ),
            ]
        );
        assert_eq!(sides(&priced), (304.0, 0.0));
    }

    #[rstest]
    fn an_explicit_cache_read_bills_at_the_explicit_price() {
        let prices = prices(&[
            (INPUT, Standard, BASE, 1.0),
            (Meter::CACHE_READ, Standard, BASE, 0.5),
            (Meter::EXPLICIT_CACHE_READ, Standard, BASE, 0.25),
        ]);
        let read = |mode| Usage {
            prompt_tokens: 100,
            tokens: Tokens {
                cache_read: BTreeMap::from([((TokenKind::Text, mode), 100)]),
                ..Tokens::default()
            },
            ..Usage::default()
        };
        assert_eq!(
            sides(&priced(&prices, &read(CacheReadMode::Explicit))),
            (25.0, 0.0)
        );
        assert_eq!(
            sides(&priced(&prices, &read(CacheReadMode::Implicit))),
            (50.0, 0.0)
        );
    }

    #[rstest]
    #[case::characters_replace_text_tokens(4.0, 400, (1600.0, vec![(CHARACTER, 1600.0)]))]
    #[case::free_characters_still_replace_text_tokens(0.0, 400, (0.0, vec![(CHARACTER, 0.0)]))]
    #[case::no_characters_reported(4.0, 0, (100.0, vec![(INPUT, 100.0)]))]
    fn characters_replace_text_tokens_when_the_row_prices_them(
        #[case] character_price: f64,
        #[case] characters: u64,
        #[case] expected: (f64, Vec<(Meter, f64)>),
    ) {
        let prices = prices(&[
            (INPUT, Standard, BASE, 1.0),
            (CHARACTER, Standard, BASE, character_price),
        ]);
        let usage = Usage {
            characters: Characters {
                prompt: characters,
                completion: 0,
            },
            ..text(100, 100, 0)
        };
        let priced = priced(&prices, &usage);

        assert_eq!((priced.prompt.get(), billed(&priced)), expected);
    }

    #[rstest]
    fn characters_without_a_price_leave_the_text_tokens_billed() {
        let prices = prices(&[(INPUT, Standard, BASE, 1.0)]);
        let usage = Usage {
            characters: Characters {
                prompt: 400,
                completion: 0,
            },
            ..text(100, 100, 0)
        };
        let priced = priced(&prices, &usage);

        assert_eq!(billed(&priced), [(INPUT, 100.0)]);
        assert_eq!(priced.missing, [CHARACTER]);
    }

    fn multimodal() -> Usage {
        Usage {
            prompt_tokens: 60,
            tokens: Tokens {
                input: BTreeMap::from([
                    (TokenKind::Audio, 10),
                    (TokenKind::Image, 20),
                    (TokenKind::Video, 30),
                ]),
                ..Tokens::default()
            },
            durations: BTreeMap::from([
                (DurationMeter::InputAudio, Duration::from_millis(2_500)),
                (DurationMeter::InputVideo, Duration::from_secs(4)),
            ]),
            images: Images {
                input: 3,
                ..Images::default()
            },
            search: Search {
                queries: 2,
                ..Search::default()
            },
            ..Usage::default()
        }
    }

    #[rstest]
    fn a_per_second_or_per_image_price_replaces_that_modalitys_tokens() {
        let image = Meter::Input(InputUnit::Image);
        let audio_second = Meter::Input(InputUnit::AudioSecond);
        let video_second = Meter::Input(InputUnit::VideoSecond { over_seconds: None });
        let query = Meter::Input(InputUnit::Query { over_results: None });
        let prices = prices(&[
            (INPUT, Standard, BASE, 1.0),
            (image.clone(), Standard, BASE, 100.0),
            (audio_second.clone(), Standard, BASE, 8.0),
            (video_second.clone(), Standard, BASE, 16.0),
            (query.clone(), Standard, BASE, 0.5),
        ]);
        let priced = priced(&prices, &multimodal());

        assert_eq!(
            billed(&priced),
            [
                (image, 300.0),
                (video_second, 64.0),
                (audio_second, 20.0),
                (query, 1.0)
            ]
        );
        assert_eq!(sides(&priced), (385.0, 0.0));
    }

    #[rstest]
    fn modality_tokens_bill_at_their_rate_or_the_text_rate() {
        let prices = prices(&[
            (INPUT, Standard, BASE, 1.0),
            (AUDIO_INPUT, Standard, BASE, 4.0),
        ]);
        let priced = priced(&prices, &multimodal());

        assert_eq!(
            billed(&priced),
            [
                (AUDIO_INPUT, 40.0),
                (Meter::Input(InputUnit::Token(TokenKind::Image)), 20.0),
                (Meter::Input(InputUnit::Token(TokenKind::Video)), 30.0),
            ]
        );
        assert_eq!(
            priced
                .lines
                .iter()
                .map(|line| line.fallback_from.clone())
                .collect::<Vec<_>>(),
            [None, Some(INPUT), Some(INPUT)]
        );
        assert_eq!(priced.missing.len(), 4);
    }

    #[rstest]
    fn the_completion_side_bills_each_modality_and_reasoning() {
        let audio = Meter::Output(OutputUnit::Token(TokenKind::Audio));
        let prices = prices(&[
            (OUTPUT, Standard, BASE, 2.0),
            (audio.clone(), Standard, BASE, 16.0),
            (Meter::REASONING, Standard, BASE, 4.0),
        ]);
        let usage = Usage {
            tokens: Tokens {
                output: BTreeMap::from([
                    (TokenKind::Text, 10),
                    (TokenKind::Audio, 2),
                    (TokenKind::Image, 5),
                ]),
                reasoning: 3,
                ..Tokens::default()
            },
            ..Usage::default()
        };
        let priced = priced(&prices, &usage);

        assert_eq!(
            billed(&priced),
            [
                (OUTPUT, 20.0),
                (audio, 32.0),
                (Meter::REASONING, 12.0),
                (Meter::Output(OutputUnit::Token(TokenKind::Image)), 10.0),
            ]
        );
        assert_eq!(sides(&priced), (0.0, 74.0));
    }

    #[rstest]
    #[case::eu_residency(
        CallContext { residency: Some(Residency::Eu), ..call() },
        (150.0, 30.0)
    )]
    #[case::us_residency_without_a_multiplier(
        CallContext { residency: Some(Residency::Us), ..call() },
        (100.0, 20.0)
    )]
    #[case::fedramp(CallContext { fedramp_endpoint: true, ..call() }, (200.0, 40.0))]
    #[case::regional_endpoint(CallContext { non_global_endpoint: true, ..call() }, (125.0, 25.0))]
    #[case::residency_and_regional_endpoint_compound(
        CallContext { residency: Some(Residency::Eu), non_global_endpoint: true, ..call() },
        (187.5, 37.5)
    )]
    #[case::no_call_fact(call(), (100.0, 20.0))]
    fn an_uplift_applies_only_to_the_call_it_names(
        #[case] call: CallContext,
        #[case] expected: (f64, f64),
    ) {
        let prices = prices(&[(INPUT, Standard, BASE, 1.0), (OUTPUT, Standard, BASE, 2.0)]);
        let adjustments = Adjustments::new([
            (
                Uplift::Residency(Residency::Eu),
                Multiplier::new(1.5).unwrap(),
            ),
            (Uplift::FedrampEndpoint, Multiplier::new(2.0).unwrap()),
            (Uplift::NonGlobalEndpoint, Multiplier::new(1.25).unwrap()),
        ]);
        let priced = priced_with(&prices, &adjustments, &text(100, 100, 10), &call);

        assert_eq!(sides(&priced), expected);
        assert_eq!(
            priced.lines.iter().map(|line| line.amount).sum::<Usd>(),
            priced.total()
        );
    }

    #[rstest]
    #[case::two_hours(
        CallContext { completion_window: Some(CompletionWindow::TwoHours), ..call() },
        (70.0, 14.0)
    )]
    #[case::eight_hours(
        CallContext { completion_window: Some(CompletionWindow::EightHours), ..call() },
        (60.0, 12.0)
    )]
    #[case::window_and_residency_compound(
        CallContext {
            completion_window: Some(CompletionWindow::EightHours),
            residency: Some(Residency::Eu),
            ..call()
        },
        (90.0, 18.0)
    )]
    #[case::only_standard_processing_is_discounted(
        CallContext {
            completion_window: Some(CompletionWindow::TwoHours),
            ..tier_call(crate::price::ServiceTier::Priority)
        },
        (100.0, 20.0)
    )]
    #[case::no_window(call(), (100.0, 20.0))]
    fn a_completion_window_discount_applies_only_to_the_window_the_call_names(
        #[case] call: CallContext,
        #[case] expected: (f64, f64),
    ) {
        let prices = prices(&[(INPUT, Standard, BASE, 1.0), (OUTPUT, Standard, BASE, 2.0)]);
        let discount = |factor: f64| Multiplier::from(DiscountMultiplier::new(factor).unwrap());
        let adjustments = Adjustments::new([
            (
                Uplift::CompletionWindow(CompletionWindow::TwoHours),
                discount(0.7),
            ),
            (
                Uplift::CompletionWindow(CompletionWindow::EightHours),
                discount(0.6),
            ),
            (
                Uplift::Residency(Residency::Eu),
                Multiplier::new(1.5).unwrap(),
            ),
        ]);
        let priced = priced_with(&prices, &adjustments, &text(100, 100, 10), &call);

        assert_eq!(sides(&priced), expected);
    }

    #[rstest]
    #[case::speed(
        CallContext { speed: Some(Speed::Fast), ..call() },
        (300.0, 60.0)
    )]
    #[case::inference_geo(
        CallContext { inference_geo: Some(InferenceGeo::new("US")), ..call() },
        (150.0, 30.0)
    )]
    #[case::another_geo(
        CallContext { inference_geo: Some(InferenceGeo::new("eu")), ..call() },
        (100.0, 20.0)
    )]
    #[case::speed_then_geo(
        CallContext {
            speed: Some(Speed::Fast),
            inference_geo: Some(InferenceGeo::new("us")),
            ..call()
        },
        (450.0, 90.0)
    )]
    fn a_speed_or_geo_uplift_the_row_carries_applies_to_the_call_that_names_it(
        #[case] call: CallContext,
        #[case] expected: (f64, f64),
    ) {
        let prices = prices(&[(INPUT, Standard, BASE, 1.0), (OUTPUT, Standard, BASE, 2.0)]);
        let adjustments = Adjustments::new([
            (Uplift::Speed(Speed::Fast), Multiplier::new(3.0).unwrap()),
            (
                Uplift::InferenceGeo(InferenceGeo::new("us")),
                Multiplier::new(1.5).unwrap(),
            ),
        ]);
        let priced = priced_with(&prices, &adjustments, &text(100, 100, 10), &call);

        assert_eq!(sides(&priced), expected);
    }

    #[rstest]
    #[case::batch(CallContext { channel: Channel::Batch, ..call() })]
    #[case::custom_pricing(CallContext { overlay: Some(Prices::default()), ..call() })]
    fn a_batch_call_or_one_with_custom_pricing_is_unpriced_not_billed_online(
        #[case] call: CallContext,
    ) {
        let prices = prices(&[(INPUT, Standard, BASE, 1.0), (OUTPUT, Standard, BASE, 2.0)]);
        assert_eq!(
            calculate(&prices, &Adjustments::default(), &text(100, 100, 10), &call),
            Outcome::Unpriced {
                missing: vec![INPUT, OUTPUT]
            }
        );
    }

    #[rstest]
    fn an_open_off_peak_window_bills_the_off_peak_rates() {
        let prices = prices_with(
            &[(INPUT, Standard, BASE, 1.0), (OUTPUT, Standard, BASE, 2.0)],
            off_peak_all_day(OffPeakRates {
                input: UnitPrice::new(0.5),
                ..OffPeakRates::default()
            }),
            Billing::default(),
        );
        assert_eq!(sides(&priced(&prices, &text(100, 100, 10))), (50.0, 20.0));
    }

    #[rstest]
    fn usage_no_price_covers_is_unpriced() {
        let prices = prices(&[(CHARACTER, Standard, BASE, 1.0)]);
        assert_eq!(
            calculate(
                &prices,
                &Adjustments::default(),
                &text(100, 100, 10),
                &call()
            ),
            Outcome::Unpriced {
                missing: vec![INPUT, OUTPUT]
            }
        );
    }

    #[rstest]
    fn no_usage_is_priced_at_nothing() {
        let prices = prices(&[(INPUT, Standard, BASE, 1.0)]);
        let priced = priced(&prices, &Usage::default());

        assert_eq!(sides(&priced), (0.0, 0.0));
        assert!(priced.lines.is_empty());
    }

    /// Standard and priority rates with `_decisions` rates for the standard tier, laid out like the bundled
    /// `gpt-6-luna` row
    fn tiered_decisions_row() -> Prices {
        use crate::price::{Price, ServiceTier::Priority, When};
        let online = |meter: Meter, tier, band, rate| {
            (
                Price::online(meter, When { tier, band }),
                UnitPrice::new(rate).unwrap(),
            )
        };
        let decisions = |meter: Meter, band, rate| {
            (
                Price {
                    meter,
                    channel: Channel::Decisions,
                    when: When {
                        tier: Standard,
                        band,
                    },
                },
                UnitPrice::new(rate).unwrap(),
            )
        };
        Prices::new(
            [
                online(INPUT, Standard, BASE, 1e-7),
                online(INPUT, Standard, over(272_000), 2e-7),
                online(INPUT, Priority, BASE, 2e-7),
                online(INPUT, Priority, over(272_000), 4e-7),
                online(OUTPUT, Standard, BASE, 5e-7),
                online(OUTPUT, Standard, over(272_000), 7.5e-7),
                online(OUTPUT, Priority, BASE, 1e-6),
                online(OUTPUT, Priority, over(272_000), 1.5e-6),
                decisions(INPUT, BASE, 1e-7),
                decisions(INPUT, over(272_000), 2e-7),
                decisions(OUTPUT, BASE, 0.0),
                decisions(OUTPUT, over(272_000), 0.0),
            ]
            .into(),
            None,
            Billing::default(),
        )
    }

    #[rstest]
    #[case::standard(1_000, Standard, (1e-4, 0.0))]
    #[case::standard_over_272k(300_000, Standard, (0.06, 0.0))]
    #[case::priority_keeps_its_own_rates(1_000, ServiceTier::Priority, (2e-4, 1e-4))]
    #[case::priority_over_272k(300_000, ServiceTier::Priority, (0.12, 1.5e-4))]
    fn a_decisions_call_reads_decisions_rates_only_where_its_tier_has_none_of_its_own(
        #[case] prompt_tokens: u64,
        #[case] tier: ServiceTier,
        #[case] expected: (f64, f64),
    ) {
        let call = CallContext {
            tier,
            channel: Channel::Decisions,
            ..call()
        };
        let Outcome::Priced(priced) = calculate(
            &tiered_decisions_row(),
            &Adjustments::default(),
            &text(prompt_tokens, prompt_tokens, 100),
            &call,
        ) else {
            panic!("a decisions call is priced");
        };
        let (prompt, completion) = sides(&priced);
        assert!(
            (prompt - expected.0).abs() < 1e-12,
            "{prompt} != {}",
            expected.0
        );
        assert!(
            (completion - expected.1).abs() < 1e-12,
            "{completion} != {}",
            expected.1
        );
    }
}
