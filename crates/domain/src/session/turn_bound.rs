//! The upper bound of one realtime turn window (design §8.18.5.3): the context the model can
//! read, the audio that can arrive in the longest window plus the audio the provider declares it
//! sends itself, and the output the session is capped to. A transcription-only window is bounded
//! by those seconds at the price per second. A window with a meter the price table does not price, or that the gateway cannot
//! bound, is refused at admission under every scope ([`PRICE_REQUIRED`], [`BOUND_REQUIRED`]), so it
//! is never admitted and then settled at nothing (user ruling 2026-12-04).

use std::time::Duration;

use crate::cost::apply::PricingContext;
use crate::cost::bound::{
    BOUND_REQUIRED, PRICE_MISSING, PRICE_REQUIRED, Unboundable, UpperBound, price_upper_bound,
};
use crate::cost::meter::{InputUnit, Meter};
use crate::cost::price::{Adjustments, Band, Channel, Prices, RateTier};
use crate::cost::version::PriceVersion;
use crate::money::Quantity;
use crate::usage::{ServiceUnit, Usage};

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
/// A gateway-metered window ([`gateway_metered`]): both units it bills are priced, but the gateway
/// has no cap on its text messages, so the window has no bound; refused under a hard budget only.
const MESSAGES_UNCAPPED: Unboundable = Unboundable {
    unit: "input_text_messages",
    reason: "messages_not_capped",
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
    /// The seconds of input audio the provider sends upstream itself in one window, apart from
    /// the client's (Nova Sonic's trigger audio before a text turn, declared by the provider
    /// through `RealtimeProvider::injected_response_audio_seconds`); zero for every other one.
    /// They go upstream at once, not in real time, so they add to the longest window's audio.
    pub injected_audio_seconds: u64,
}

/// The seconds of the longest window, rounded up: the most seconds one window bills.
pub fn window_seconds(max_turn_window: Duration) -> u64 {
    max_turn_window.as_secs() + u64::from(max_turn_window.subsec_nanos() > 0)
}

/// The most seconds of input audio one window carries: the longest window plus the audio the
/// provider sends itself.
fn window_audio_seconds(ctx: &TurnCtx<'_>) -> Result<u64, Unboundable> {
    window_seconds(ctx.max_turn_window)
        .checked_add(ctx.injected_audio_seconds)
        .ok_or(OVERFLOW)
}

/// The price table bills text messages and seconds of input audio and no text tokens (xai voice):
/// the gateway's own counts of seconds and messages are the authority, and no token meter of the
/// window is billed. Both of its units must be priced; a table missing either is not gateway
/// metered and is bounded, and refused, as any other. A unit is priced when billing finds a rate
/// for it ([`Prices::peak_rate`], the lookup `apply` bills with): the seconds of input audio take
/// the catalog's `input_cost_per_second` (`InputUnit::Second`) when they have no rate of their own.
pub fn gateway_metered(prices: &Prices) -> bool {
    let priced = |meter: Meter| {
        prices
            .peak_rate(&meter, Channel::Online, RateTier::Standard, Band::Base)
            .is_some()
    };
    priced(Meter::Input(InputUnit::TextMessage))
        && priced(Meter::Input(InputUnit::AudioSecond))
        && !priced(Meter::TEXT_INPUT)
}

/// The bound of one window. A transcription-only window bills the seconds of its audio, so its
/// bound is the seconds of the longest window at the price per second (`AudioInSeconds`, the
/// catalog's `input_cost_per_second`); context and output cap play no part. Any other window is
/// bounded by [`conversation_bound`]. A meter the window bills without a price refuses the bound
/// with [`PRICE_REQUIRED`], a context or output cap the gateway does not know with
/// [`BOUND_REQUIRED`]; admission refuses both under every scope (user ruling 2026-12-04). A
/// gateway-metered table ([`gateway_metered`]: seconds and messages, both priced) bills no token
/// meter, so the token meters its conversation bound finds unpriced are not a missing price of a
/// billed unit: that refusal is [`MESSAGES_UNCAPPED`], and it and any other refusal of the table
/// are refused under a hard budget only (its messages have no cap the gateway can bound; user
/// ruling 2026-12-06 refuses a missing price under every scope).
pub fn bound(ctx: &TurnCtx<'_>, price: &PriceVersion) -> Result<UpperBound, Unboundable> {
    let pricing = PricingContext {
        at: ctx.at,
        explicit_cache: false,
        price_version: *price,
    };
    if ctx.transcription {
        let seconds = window_audio_seconds(ctx).map_err(required)?;
        let mut units = Usage::estimated();
        units
            .service
            .insert(ServiceUnit::AudioInSeconds, Quantity::from_u64(seconds));
        return price_upper_bound(ctx.prices, ctx.adjustments, &units, &pricing)
            .map_err(price_required);
    }
    if gateway_metered(ctx.prices) {
        return conversation_bound(ctx, &pricing).map_err(uncapped_messages);
    }
    conversation_bound(ctx, &pricing).map_err(required)
}

/// The bound of the input transcription one window of a conversation session can bill under a
/// transcription model's own catalog entry, `prices` (ruling 132): a model priced by the second
/// bills the seconds of the longest window; any other bills the audio tokens of those seconds and
/// at most as many transcript tokens. A transcription model whose meter has no price refuses the
/// bound with [`PRICE_REQUIRED`] (ruling 71).
pub fn transcription_bound(
    ctx: &TurnCtx<'_>,
    prices: &Prices,
    adjustments: &Adjustments,
    price: &PriceVersion,
) -> Result<UpperBound, Unboundable> {
    let pricing = PricingContext {
        at: ctx.at,
        explicit_cache: false,
        price_version: *price,
    };
    let seconds = window_audio_seconds(ctx).map_err(required)?;
    let mut units = Usage::estimated();
    let per_second = prices
        .peak_rate(
            &Meter::Input(InputUnit::AudioSecond),
            Channel::Online,
            RateTier::Standard,
            Band::Base,
        )
        .is_some();
    if per_second {
        units
            .service
            .insert(ServiceUnit::AudioInSeconds, Quantity::from_u64(seconds));
    } else {
        let tokens = seconds
            .checked_mul(ctx.audio_tokens_per_second)
            .ok_or(OVERFLOW)
            .map_err(required)?;
        units.audio_in = tokens;
        units.output_text = tokens;
    }
    price_upper_bound(prices, adjustments, &units, &pricing).map_err(price_required)
}

/// The unpriced token meters of a gateway-metered window are [`MESSAGES_UNCAPPED`]; any other
/// refusal stays.
fn uncapped_messages(refusal: Unboundable) -> Unboundable {
    if refusal.reason == PRICE_MISSING {
        MESSAGES_UNCAPPED
    } else {
        refusal
    }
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

/// Any refusal of a conversation window refuses it under every scope: a missing price as
/// [`PRICE_REQUIRED`], a context, output cap or size the gateway cannot bound as [`BOUND_REQUIRED`].
fn required(refusal: Unboundable) -> Unboundable {
    if refusal.reason == PRICE_MISSING {
        return price_required(refusal);
    }
    Unboundable {
        unit: refusal.unit,
        reason: BOUND_REQUIRED,
    }
}

/// The dearest way a conversation window can bill: the context priced as text or as audio,
/// whichever costs more, plus the audio of the longest window and the capped output priced as
/// text or as audio, whichever costs more. Every one of the four ways must be priced: a window
/// can bill any of them, so one meter without a price refuses the bound even when another way
/// prices.
fn conversation_bound(
    ctx: &TurnCtx<'_>,
    pricing: &PricingContext,
) -> Result<UpperBound, Unboundable> {
    let context = ctx.context_tokens.ok_or(MISSING_CONTEXT)?;
    let cap = ctx.max_output_tokens.ok_or(OUTPUT_UNCAPPED)?;
    let window_audio = window_audio_seconds(ctx)?
        .checked_mul(ctx.audio_tokens_per_second)
        .ok_or(OVERFLOW)?;
    let mut dearest: Option<UpperBound> = None;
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
            let priced = price_upper_bound(ctx.prices, ctx.adjustments, &units, pricing)?;
            if dearest
                .as_ref()
                .is_none_or(|best| priced.amount > best.amount)
            {
                dearest = Some(priced);
            }
        }
    }
    dearest.ok_or(OVERFLOW)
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
