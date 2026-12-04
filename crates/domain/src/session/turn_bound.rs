//! The upper bound of one realtime turn window (design §8.18.5.3): the context the model can
//! read, the audio that can arrive in the longest window and the output the session is capped
//! to. A transcription-only window is bounded by the seconds of the longest window at the price
//! per second. A window with a meter the price table does not price is refused at admission under
//! every scope ([`PRICE_REQUIRED`]), so it is never admitted and then settled at nothing (user
//! ruling 2026-12-04).

use std::time::Duration;

use crate::cost::apply::PricingContext;
use crate::cost::bound::{PRICE_REQUIRED, Unboundable, UpperBound, price_upper_bound};
use crate::cost::meter::{InputUnit, Meter};
use crate::cost::price::{Adjustments, Price, Prices, When};
use crate::cost::version::PriceVersion;
use crate::money::Quantity;
use crate::usage::{ServiceUnit, Usage};

/// The reason [`price_upper_bound`] gives for a non-zero meter without a price.
const PRICE_MISSING: &str = "price_missing";

const MISSING_CONTEXT: Unboundable = Unboundable {
    unit: "input_text_tokens",
    reason: "missing_input",
};
const OUTPUT_UNCAPPED: Unboundable = Unboundable {
    unit: "output_audio_tokens",
    reason: "output_not_capped",
};
const OVERFLOW: Unboundable = Unboundable {
    unit: "input_audio_tokens",
    reason: "overflow",
};

/// What the bound of a window is computed from.
#[derive(Debug, Clone, Copy)]
pub struct TurnCtx<'a> {
    pub prices: &'a Prices,
    pub adjustments: &'a Adjustments,
    /// The operation's `event_at`.
    pub at: jiff::Timestamp,
    /// The most input tokens the model reads (`max_input_tokens`); `None` cannot be bounded.
    pub context_tokens: Option<u64>,
    pub max_turn_window: Duration,
    /// The most audio tokens one second of input can amount to.
    pub audio_tokens_per_second: u64,
    /// The session's `max_response_output_tokens`; `None` when the provider cannot cap it.
    pub max_output_tokens: Option<u64>,
    /// The session only transcribes its input audio, billed by the second.
    pub transcription: bool,
}

/// The seconds of the longest window, rounded up: the most seconds one window bills.
pub fn window_seconds(max_turn_window: Duration) -> u64 {
    max_turn_window.as_secs() + u64::from(max_turn_window.subsec_nanos() > 0)
}

/// The price table bills text messages and no text tokens (xai voice): the gateway's own counts
/// of seconds and messages are the authority, and no token meter of the window is billed.
pub fn gateway_metered(prices: &Prices) -> bool {
    let priced = |meter: Meter| prices.get(&Price::online(meter, When::default())).is_some();
    priced(Meter::Input(InputUnit::TextMessage)) && !priced(Meter::TEXT_INPUT)
}

/// The bound of one window. A transcription-only window bills the seconds of its audio, so its
/// bound is the seconds of the longest window at the price per second (`AudioInSeconds`, the
/// catalog's `input_cost_per_second`); context and output cap play no part. Any other window is
/// bounded by [`conversation_bound`]. A meter the window bills without a price refuses the bound
/// with [`PRICE_REQUIRED`], which admission refuses under every scope; a context or output cap
/// the gateway does not know refuses it only under a hard budget.
pub fn bound(ctx: &TurnCtx<'_>, price: &PriceVersion) -> Result<UpperBound, Unboundable> {
    let pricing = PricingContext {
        at: ctx.at,
        explicit_cache: false,
        price_version: *price,
    };
    if ctx.transcription {
        let mut units = Usage::estimated();
        units.service.insert(
            ServiceUnit::AudioInSeconds,
            Quantity::from_u64(window_seconds(ctx.max_turn_window)),
        );
        return price_upper_bound(ctx.prices, ctx.adjustments, &units, &pricing)
            .map_err(price_required);
    }
    conversation_bound(ctx, &pricing).map_err(|refusal| {
        if gateway_metered(ctx.prices) {
            refusal
        } else {
            price_required(refusal)
        }
    })
}

/// A missing price is a [`PRICE_REQUIRED`] refusal of the same unit; any other refusal stays.
fn price_required(refusal: Unboundable) -> Unboundable {
    if refusal.reason == PRICE_MISSING {
        Unboundable {
            unit: refusal.unit,
            reason: PRICE_REQUIRED,
        }
    } else {
        refusal
    }
}

/// The dearest way a conversation window can bill: the context priced as text or as audio,
/// whichever costs more, plus the audio of the longest window and the capped output priced as
/// text or as audio, whichever costs more.
fn conversation_bound(
    ctx: &TurnCtx<'_>,
    pricing: &PricingContext,
) -> Result<UpperBound, Unboundable> {
    let context = ctx.context_tokens.ok_or(MISSING_CONTEXT)?;
    let cap = ctx.max_output_tokens.ok_or(OUTPUT_UNCAPPED)?;
    let window_audio = window_seconds(ctx.max_turn_window)
        .checked_mul(ctx.audio_tokens_per_second)
        .ok_or(OVERFLOW)?;
    let mut dearest: Option<UpperBound> = None;
    let mut refused: Option<Unboundable> = None;
    for input_audio in [false, true] {
        for output_audio in [false, true] {
            let units = window_usage(
                Shape {
                    context,
                    window_audio,
                    cap,
                },
                input_audio,
                output_audio,
            )?;
            match price_upper_bound(ctx.prices, ctx.adjustments, &units, pricing) {
                Ok(priced) => {
                    if dearest
                        .as_ref()
                        .is_none_or(|best| priced.amount > best.amount)
                    {
                        dearest = Some(priced);
                    }
                }
                Err(error) => refused = refused.or(Some(error)),
            }
        }
    }
    dearest.ok_or_else(|| refused.unwrap_or(OVERFLOW))
}

struct Shape {
    context: u64,
    window_audio: u64,
    cap: u64,
}

fn window_usage(shape: Shape, input_audio: bool, output_audio: bool) -> Result<Usage, Unboundable> {
    let mut usage = Usage::estimated();
    if input_audio {
        usage.audio_in = shape.context;
    } else {
        usage.input_uncached = shape.context;
    }
    usage.audio_in = usage
        .audio_in
        .checked_add(shape.window_audio)
        .ok_or(OVERFLOW)?;
    if output_audio {
        usage.audio_out = shape.cap;
    } else {
        usage.output_text = shape.cap;
    }
    Ok(usage)
}
