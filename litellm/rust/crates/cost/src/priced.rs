use std::time::Duration;

use crate::money::{UnitPrice, Usd};
use crate::price::Meter;

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Priced(Priced),
    /// No meter with usage had a price
    Unpriced {
        missing: Vec<Meter>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Priced {
    /// One line per billed meter, fallbacks included
    pub lines: Vec<Line>,
    /// Meters with usage and no price and no fallback
    pub missing: Vec<Meter>,
    /// The prompt-side lines summed in Python's order, then uplifted
    pub prompt: Usd,
    /// The completion-side lines summed in Python's order, then uplifted
    pub completion: Usd,
}

impl Priced {
    pub fn total(&self) -> Usd {
        self.prompt + self.completion
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// The meter this line bills
    pub meter: Meter,
    /// How much of the meter the call used
    pub quantity: Quantity,
    /// Rate after off-peak and before uplifts
    pub unit_price: UnitPrice,
    /// `unit_price * quantity` times every uplift that applies
    pub amount: Usd,
    /// The meter whose rate was borrowed, when this meter had none
    pub fallback_from: Option<Meter>,
    /// Which half of Python's `(prompt, completion)` pair the line belongs to
    pub side: Side,
}

/// A billed amount of one meter
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quantity {
    Count(u64),
    Duration(Duration),
    /// A count a provider reports with a fraction, such as OCR credits
    Fraction(f64),
}

/// Meters Python bills as one total (video, Replicate, Amazon Transcribe) take a fixed side, chosen in 09
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prompt,
    Completion,
}

/// A length of time in seconds as the caller measured it. A `Duration` rounds to the nanosecond, which moves the
/// last bits of the amount a per-second rate bills
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(transparent))]
pub struct Seconds(pub f64);

impl Seconds {
    /// The time a rate bills: nothing for a length below zero or one that is not a number
    pub fn billed(self) -> Quantity {
        Quantity::Fraction(if self.0.is_finite() {
            self.0.max(0.0)
        } else {
            0.0
        })
    }
}
