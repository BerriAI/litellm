//! The upper bound of one realtime turn window (design §8.18.5.3): the context the model can
//! read, the audio that can arrive in the longest window, the transcription of that audio and the
//! output the session is capped to.

use std::time::Duration;

use crate::cost::apply::PricingContext;
use crate::cost::bound::{Unboundable, UpperBound, price_upper_bound};
use crate::cost::price::{Adjustments, Prices};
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
    /// The session transcribes its input audio, billed by the second.
    pub transcription: bool,
}

/// The dearest way the window can bill: the context priced as text or as audio, whichever
/// costs more, plus the audio of the longest window, its transcription and the capped output
/// priced as text or as audio, whichever costs more. A meter without a price refuses the
/// bound, so a hard-budget scope rejects the session instead of under-reserving.
pub fn bound(ctx: &TurnCtx<'_>, price: &PriceVersion) -> Result<UpperBound, Unboundable> {
    let context = ctx.context_tokens.ok_or(MISSING_CONTEXT)?;
    let cap = ctx.max_output_tokens.ok_or(OUTPUT_UNCAPPED)?;
    let window_secs =
        ctx.max_turn_window.as_secs() + u64::from(ctx.max_turn_window.subsec_nanos() > 0);
    let window_audio = window_secs
        .checked_mul(ctx.audio_tokens_per_second)
        .ok_or(OVERFLOW)?;
    let pricing = PricingContext {
        at: ctx.at,
        explicit_cache: false,
        price_version: *price,
    };
    let mut dearest: Option<UpperBound> = None;
    let mut refused: Option<Unboundable> = None;
    for input_audio in [false, true] {
        for output_audio in [false, true] {
            let units = window_usage(
                Shape {
                    context,
                    window_audio,
                    window_secs,
                    cap,
                    transcription: ctx.transcription,
                },
                input_audio,
                output_audio,
            )?;
            match price_upper_bound(ctx.prices, ctx.adjustments, &units, &pricing) {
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
    window_secs: u64,
    cap: u64,
    transcription: bool,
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
    if shape.transcription && shape.window_secs > 0 {
        usage.service.insert(
            ServiceUnit::AudioInSeconds,
            Quantity::from_u64(shape.window_secs),
        );
    }
    Ok(usage)
}
