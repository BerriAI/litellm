//! The upper bound of a realtime turn window (plan P4 Task 10; design §8.18.5.3).

use std::collections::BTreeMap;
use std::time::Duration;

use litellm_domain::cost::bound::Unboundable;
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::price::{Adjustments, Billing, Price, Prices, When};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::CatalogVersionId;
use litellm_domain::money::{Money, UnitPrice};
use litellm_domain::session::turn_bound::{TurnCtx, bound, gateway_metered, window_seconds};
use rust_decimal::Decimal;
use ulid::Ulid;

const TEXT_IN: Meter = Meter::TEXT_INPUT;
const AUDIO_IN: Meter = Meter::Input(InputUnit::Token(TokenKind::Audio));
const TEXT_OUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Text));
const AUDIO_OUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Audio));
const SECONDS_IN: Meter = Meter::Input(InputUnit::AudioSecond);

fn dec(n: i64) -> Decimal {
    Decimal::from(n)
}

fn prices(rates: &[(Meter, i64)]) -> Prices {
    let rates: BTreeMap<Price, UnitPrice> = rates
        .iter()
        .map(|(meter, rate)| {
            (
                Price::online(meter.clone(), When::default()),
                UnitPrice::new(dec(*rate)).unwrap(),
            )
        })
        .collect();
    Prices::new(rates, None, Billing::default(), None)
}

fn version() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(0),
    }
}

struct Window {
    context: Option<u64>,
    output_cap: Option<u64>,
    transcription: bool,
    /// Seconds of audio the provider sends itself per window.
    injected: u64,
}

fn window(context: u64, output_cap: u64) -> Window {
    Window {
        context: Some(context),
        output_cap: Some(output_cap),
        transcription: false,
        injected: 0,
    }
}

fn run(prices: &Prices, w: &Window) -> Result<Money, Unboundable> {
    let adjustments = Adjustments::default();
    let ctx = TurnCtx {
        prices,
        adjustments: &adjustments,
        at: jiff::Timestamp::from_second(1_800_000_000).unwrap(),
        context_tokens: w.context,
        max_turn_window: Duration::from_secs(10),
        audio_tokens_per_second: 5,
        max_output_tokens: w.output_cap,
        transcription: w.transcription,
        injected_audio_seconds: w.injected,
    };
    bound(&ctx, &version()).map(|b| b.amount)
}

#[test]
fn turn_bound_uses_max_of_text_and_audio_input_price() {
    let window_audio = 10 * 5;
    for (text, audio) in [(3, 7), (7, 3)] {
        let p = prices(&[
            (TEXT_IN, text),
            (AUDIO_IN, audio),
            (TEXT_OUT, 2),
            (AUDIO_OUT, 4),
        ]);
        let dearer = text.max(audio);
        let expected = 1000 * dearer + window_audio * audio + 20 * 4;
        assert_eq!(
            run(&p, &window(1000, 20)).unwrap().amount(),
            dec(expected),
            "text {text} audio {audio}"
        );
    }
}

#[test]
fn turn_bound_prices_output_at_the_dearer_of_text_and_audio() {
    let audio_dearer = prices(&[(TEXT_IN, 1), (AUDIO_IN, 1), (TEXT_OUT, 2), (AUDIO_OUT, 9)]);
    let text_dearer = prices(&[(TEXT_IN, 1), (AUDIO_IN, 1), (TEXT_OUT, 9), (AUDIO_OUT, 2)]);
    let base = 100 + 50;
    assert_eq!(
        run(&audio_dearer, &window(100, 10)).unwrap().amount(),
        dec(base + 90)
    );
    assert_eq!(
        run(&text_dearer, &window(100, 10)).unwrap().amount(),
        dec(base + 90)
    );
}

#[test]
fn turn_bound_of_a_transcription_window_is_its_seconds_at_the_price_per_second() {
    let p = prices(&[
        (TEXT_IN, 1),
        (AUDIO_IN, 1),
        (AUDIO_OUT, 1),
        (TEXT_OUT, 1),
        (SECONDS_IN, 100),
    ]);
    let transcription = Window {
        context: None,
        output_cap: None,
        transcription: true,
        injected: 0,
    };
    assert_eq!(run(&p, &transcription).unwrap().amount(), dec(10 * 100));
    let seconds_only = prices(&[(SECONDS_IN, 7)]);
    assert_eq!(
        run(&seconds_only, &transcription).unwrap().amount(),
        dec(10 * 7)
    );
}

#[test]
fn window_seconds_rounds_a_partial_second_up() {
    assert_eq!(window_seconds(Duration::from_secs(10)), 10);
    assert_eq!(window_seconds(Duration::from_millis(10_001)), 11);
    assert_eq!(window_seconds(Duration::ZERO), 0);
}

#[test]
fn turn_bound_refuses_an_unpriced_transcription_window_under_every_scope() {
    let tokens_only = prices(&[(TEXT_IN, 1), (AUDIO_IN, 1), (AUDIO_OUT, 1), (TEXT_OUT, 1)]);
    let refused = run(
        &tokens_only,
        &Window {
            transcription: true,
            ..window(100, 10)
        },
    )
    .unwrap_err();
    assert_eq!(refused.reason, "price_required");
    assert!(refused.refused_under_every_scope());
}

#[test]
fn turn_bound_of_a_gateway_metered_table_is_refused_for_its_uncapped_messages_under_a_hard_budget_only()
 {
    let voice = prices(&[(SECONDS_IN, 1), (Meter::Input(InputUnit::TextMessage), 1)]);
    assert!(gateway_metered(&voice));
    let refused = run(&voice, &window(100, 10)).unwrap_err();
    assert_eq!(refused.reason, "messages_not_capped");
    assert_eq!(refused.unit, "input_text_messages");
    assert!(!refused.refused_under_every_scope());
    let tokens = prices(&[(TEXT_IN, 1), (Meter::Input(InputUnit::TextMessage), 1)]);
    assert!(!gateway_metered(&tokens));
}

#[test]
fn turn_bound_without_an_output_cap_or_a_context_is_refused_under_every_scope() {
    let p = prices(&[(TEXT_IN, 1), (AUDIO_IN, 1), (AUDIO_OUT, 1), (TEXT_OUT, 1)]);
    let uncapped = Window {
        output_cap: None,
        ..window(100, 0)
    };
    assert_eq!(
        run(&p, &uncapped),
        Err(Unboundable {
            unit: "output_audio_tokens",
            reason: "bound_required"
        })
    );
    let no_context = Window {
        context: None,
        ..window(0, 10)
    };
    assert_eq!(
        run(&p, &no_context),
        Err(Unboundable {
            unit: "input_text_tokens",
            reason: "bound_required"
        })
    );
    assert!(run(&p, &uncapped).unwrap_err().refused_under_every_scope());
    assert!(
        run(&p, &no_context)
            .unwrap_err()
            .refused_under_every_scope()
    );
}

#[test]
fn turn_bound_refuses_an_unpriced_audio_window_under_every_scope() {
    let no_audio_in = prices(&[(TEXT_IN, 1), (TEXT_OUT, 1), (AUDIO_OUT, 1)]);
    let refused = run(&no_audio_in, &window(100, 10)).unwrap_err();
    assert_eq!(refused.reason, "price_required");
    assert!(refused.refused_under_every_scope());
}

#[test]
fn turn_bound_refuses_a_window_when_one_way_it_can_bill_is_unpriced() {
    let no_audio_out = prices(&[(TEXT_IN, 1), (AUDIO_IN, 1), (TEXT_OUT, 1)]);
    let refused = run(&no_audio_out, &window(100, 10)).unwrap_err();
    assert_eq!(refused.reason, "price_required");
    assert!(refused.refused_under_every_scope());
    let no_text_in = prices(&[(AUDIO_IN, 1), (TEXT_OUT, 1), (AUDIO_OUT, 1)]);
    assert_eq!(
        run(&no_text_in, &window(100, 10)).unwrap_err().reason,
        "price_required"
    );
}

#[test]
fn turn_bound_of_a_message_priced_table_without_a_second_price_is_refused_under_every_scope() {
    let messages_only = prices(&[(Meter::Input(InputUnit::TextMessage), 1)]);
    assert!(!gateway_metered(&messages_only));
    let refused = run(&messages_only, &window(100, 10)).unwrap_err();
    assert!(refused.refused_under_every_scope(), "{refused:?}");
    let seconds_only = prices(&[(SECONDS_IN, 1)]);
    assert!(!gateway_metered(&seconds_only));
    assert!(
        run(&seconds_only, &window(100, 10))
            .unwrap_err()
            .refused_under_every_scope()
    );
}

#[test]
fn turn_bound_adds_the_audio_the_provider_injects_to_the_window_audio() {
    let p = prices(&[(TEXT_IN, 3), (AUDIO_IN, 7), (TEXT_OUT, 2), (AUDIO_OUT, 4)]);
    let plain = run(&p, &window(1000, 20)).unwrap().amount();
    let injected = run(
        &p,
        &Window {
            injected: 4,
            ..window(1000, 20)
        },
    )
    .unwrap()
    .amount();
    // 4 more seconds of input audio at 5 audio tokens a second and the audio price 7.
    assert_eq!(injected - plain, dec(4 * 5 * 7));
}

#[test]
fn turn_bound_of_a_transcription_window_bills_the_injected_seconds_too() {
    let seconds_only = prices(&[(SECONDS_IN, 7)]);
    let transcription = Window {
        context: None,
        output_cap: None,
        transcription: true,
        injected: 4,
    };
    assert_eq!(
        run(&seconds_only, &transcription).unwrap().amount(),
        dec((10 + 4) * 7)
    );
}

#[test]
fn turn_bound_with_injected_audio_past_the_counter_is_refused_under_every_scope() {
    let p = prices(&[
        (TEXT_IN, 1),
        (AUDIO_IN, 1),
        (TEXT_OUT, 1),
        (AUDIO_OUT, 1),
        (SECONDS_IN, 1),
    ]);
    for transcription in [false, true] {
        let refused = run(
            &p,
            &Window {
                injected: u64::MAX,
                transcription,
                ..window(100, 10)
            },
        )
        .unwrap_err();
        assert_eq!(refused.reason, "bound_required", "{transcription}");
        assert!(refused.refused_under_every_scope(), "{refused:?}");
    }
}
