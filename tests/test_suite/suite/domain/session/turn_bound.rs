//! The upper bound of a realtime turn window (plan P4 Task 10; design §8.18.5.3).

use std::collections::BTreeMap;
use std::time::Duration;

use litellm_domain::cost::bound::Unboundable;
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::price::{Adjustments, Billing, Price, Prices, When};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::CatalogVersionId;
use litellm_domain::money::{Money, UnitPrice};
use litellm_domain::session::turn_bound::{TurnCtx, bound};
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
}

fn window(context: u64, output_cap: u64) -> Window {
    Window {
        context: Some(context),
        output_cap: Some(output_cap),
        transcription: false,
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
fn turn_bound_adds_the_transcription_of_the_longest_window() {
    let p = prices(&[
        (TEXT_IN, 1),
        (AUDIO_IN, 1),
        (AUDIO_OUT, 1),
        (TEXT_OUT, 1),
        (SECONDS_IN, 100),
    ]);
    let without = run(&p, &window(100, 10)).unwrap();
    let with = run(
        &p,
        &Window {
            transcription: true,
            ..window(100, 10)
        },
    )
    .unwrap();
    assert_eq!(with.checked_sub(without).unwrap().amount(), dec(10 * 100));
}

#[test]
fn turn_bound_unboundable_when_provider_cannot_cap_output_under_hard_budget() {
    let p = prices(&[(TEXT_IN, 1), (AUDIO_IN, 1), (AUDIO_OUT, 1), (TEXT_OUT, 1)]);
    let uncapped = Window {
        output_cap: None,
        ..window(100, 0)
    };
    assert_eq!(
        run(&p, &uncapped),
        Err(Unboundable {
            unit: "output_audio_tokens",
            reason: "output_not_capped"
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
            reason: "missing_input"
        })
    );
}

#[test]
fn turn_bound_refuses_an_unpriced_audio_window() {
    let no_audio_in = prices(&[(TEXT_IN, 1), (TEXT_OUT, 1), (AUDIO_OUT, 1)]);
    let refused = run(&no_audio_in, &window(100, 10)).unwrap_err();
    assert_eq!(refused.reason, "price_missing");
}
