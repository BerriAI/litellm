//! The walk every kind billed by counted units shares: OCR pages, search queries, images, seconds of audio or
//! video, guardrail units. A handler turns one row's quote into `Charge`s, and this module tries the candidates in
//! Python's order, bills each charge at the row's rate, and applies the discount and margin the query asks for. A
//! handler answers `NextCandidate` where Python's pricing raises, and a charge whose meter the row does not price
//! bills 0.0 and is listed in `defaulted_to_zero`. Uplifts are a token rule and never reach these kinds

use crate::adjust::{Adjusted, AdjustmentKey, Discount, Margin, adjust};
use crate::call::CallContext;
use crate::money::Usd;
use crate::price::{Channel, Meter, Prices};
use crate::priced::{Line, Quantity, Side};
use crate::query::{AdjustmentPolicy, Basis, Candidate, Header, Kind, PriceSource};
use crate::quote::{Quote, Rate};
use crate::receipt::{Breakdown, PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowFacts, RowRef, RowSource};

/// One meter the call used, how much of it, and which half of Python's `(prompt, completion)` pair it bills on
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Charge {
    pub meter: Meter,
    pub quantity: Quantity,
    pub side: Side,
    /// The meter whose rate bills this charge when the row has none for `meter`
    pub fallback: Option<Meter>,
    /// How many times the priced quantity is billed, multiplied in after the rate as Python does for a video count
    pub times: u64,
}

impl Charge {
    pub(crate) fn prompt(meter: Meter, quantity: Quantity) -> Self {
        Self {
            meter,
            quantity,
            side: Side::Prompt,
            fallback: None,
            times: 1,
        }
    }

    pub(crate) fn completion(meter: Meter, quantity: Quantity) -> Self {
        Self {
            side: Side::Completion,
            ..Self::prompt(meter, quantity)
        }
    }

    pub(crate) fn times(self, times: u64) -> Self {
        Self { times, ..self }
    }

    pub(crate) fn or_rate_of(self, fallback: Meter) -> Self {
        Self {
            fallback: Some(fallback),
            ..self
        }
    }
}

/// What a handler makes of one candidate's row
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Billed {
    Charges(Vec<Charge>),
    /// Charges Python adds up with `sum()`, which compensates for rounding as it goes
    Summed(Vec<Charge>),
    /// Python's pricing raises under this candidate, so the next one is tried
    NextCandidate,
    /// A case this crate does not price yet
    NotPorted,
}

/// The call facts a unit rate is read under. A unit kind has no speed, geo or completion window
pub(crate) fn call_of(basis: &Basis) -> CallContext {
    CallContext {
        tier: basis.service_tier,
        channel: Channel::Online,
        residency: basis.residency(),
        fedramp_endpoint: false,
        non_global_endpoint: false,
        speed: None,
        inference_geo: None,
        completion_window: None,
        at: basis.at,
        overlay: None,
    }
}

/// Prices `header` by the first candidate whose row `bill` accepts
pub(crate) fn price<S: RowSource>(
    source: &S,
    header: &Header,
    kind: Kind,
    bill: impl Fn(&Prices, &Quote<'_>) -> Billed,
) -> PriceOutcome {
    price_row(source, header, kind, |_, prices, quote| bill(prices, quote))
}

/// `price` for a rule that also reads the row's facts
pub(crate) fn price_row<S: RowSource>(
    source: &S,
    header: &Header,
    kind: Kind,
    bill: impl Fn(&RowFacts, &Prices, &Quote<'_>) -> Billed,
) -> PriceOutcome {
    if header.reported.is_some() {
        return Unpriced::NotPorted(kind).into();
    }
    let attempt = |candidate: &Candidate, at: &RowRef, row: &S::Row| {
        let call = call_of(&header.basis);
        let quote = row.prices().flat().quote(&call, 0);
        let prices = row.prices().flat();
        match bill(row.facts(), prices, &quote) {
            Billed::NextCandidate => None,
            Billed::NotPorted => Some(Unpriced::NotPorted(kind).into()),
            Billed::Charges(charges) => Some(
                settled(
                    source,
                    header,
                    receipt(header, candidate, at, &quote, charges, Addition::Plain),
                )
                .into(),
            ),
            Billed::Summed(charges) => Some(
                settled(
                    source,
                    header,
                    receipt(header, candidate, at, &quote, charges, Addition::PythonSum),
                )
                .into(),
            ),
        }
    };
    let priced = match &header.source {
        PriceSource::FlatPerToken(_) | PriceSource::PerSecond { .. } => {
            return Unpriced::NotPorted(kind).into();
        }
        PriceSource::Row { row: at, .. } => source.row(at).and_then(|row| {
            header
                .candidates
                .iter()
                .find_map(|candidate| attempt(candidate, at, row))
        }),
        PriceSource::Catalog => header.candidates.iter().find_map(|candidate| {
            let at = source.resolve(candidate)?;
            attempt(candidate, &at, source.row(&at)?)
        }),
    };
    priced.unwrap_or_else(|| {
        Unpriced::NoRow {
            tried: header.candidates.clone(),
        }
        .into()
    })
}

/// A cost that is one stated amount, billed on the prompt side with no row behind it
pub(crate) fn stated<S: RowSource>(source: &S, header: &Header, amount: Usd) -> PriceOutcome {
    settled(
        source,
        header,
        Receipt {
            prompt: amount,
            ..empty(header)
        },
    )
    .into()
}

pub(crate) fn empty(header: &Header) -> Receipt {
    Receipt {
        candidate: None,
        row: None,
        lines: Vec::new(),
        defaulted_to_zero: Vec::new(),
        rates: None,
        prompt: Usd::ZERO,
        completion: Usd::ZERO,
        tools: Usd::ZERO,
        additional: Usd::ZERO,
        discount: Discount::default(),
        margin: Margin::default(),
        breakdown: Breakdown::default(),
        cache_savings: None,
        basis: header.basis.clone(),
        total: 0.0,
    }
}

#[derive(Clone, Copy)]
enum Addition {
    Plain,
    PythonSum,
}

fn receipt(
    header: &Header,
    candidate: &Candidate,
    at: &RowRef,
    quote: &Quote<'_>,
    charges: Vec<Charge>,
    addition: Addition,
) -> Receipt {
    let billed: Vec<(Charge, Option<Rate>)> = charges
        .into_iter()
        .map(|charge| {
            let rate = quote.rate(&charge.meter).or_else(|| {
                let borrowed = charge.fallback.as_ref()?;
                quote.rate(borrowed).map(|rate| Rate {
                    fallback_from: Some(borrowed.clone()),
                    ..rate
                })
            });
            (charge, rate)
        })
        .collect();
    receipt_at(header, candidate, at, billed, addition)
}

/// The receipt for charges whose rates the handler found itself, as OCR does across a deployment row and the catalog
pub(crate) fn layered_receipt(
    header: &Header,
    candidate: &Candidate,
    at: &RowRef,
    billed: Vec<(Charge, Option<Rate>)>,
) -> Receipt {
    receipt_at(header, candidate, at, billed, Addition::Plain)
}

fn receipt_at(
    header: &Header,
    candidate: &Candidate,
    at: &RowRef,
    billed: Vec<(Charge, Option<Rate>)>,
    addition: Addition,
) -> Receipt {
    let lines: Vec<Line> = billed
        .iter()
        .filter_map(|(charge, rate)| {
            let rate = rate.as_ref()?;
            Some(Line {
                meter: charge.meter.clone(),
                quantity: charge.quantity,
                unit_price: rate.unit_price,
                amount: match charge.times {
                    1 => rate.unit_price * charge.quantity,
                    times => (rate.unit_price * charge.quantity).times(times),
                },
                fallback_from: rate.fallback_from.clone(),
                side: charge.side,
            })
        })
        .collect();
    let side_total = |side: Side| -> Usd {
        let amounts = lines
            .iter()
            .filter(|line| line.side == side)
            .map(|line| line.amount);
        match addition {
            Addition::Plain => amounts.sum(),
            Addition::PythonSum => Usd::python_sum(amounts),
        }
    };
    Receipt {
        candidate: Some(candidate.clone()),
        row: Some(at.clone()),
        defaulted_to_zero: billed
            .iter()
            .filter(|(_, rate)| rate.is_none())
            .map(|(charge, _)| charge.meter.clone())
            .collect(),
        prompt: side_total(Side::Prompt),
        completion: side_total(Side::Completion),
        lines,
        ..empty(header)
    }
}

/// Applies the discount and margin the header asks for and settles the total
pub(crate) fn settled<S: RowSource>(source: &S, header: &Header, receipt: Receipt) -> Receipt {
    let original = receipt.original();
    let Adjusted {
        cost,
        discount,
        margin,
    } = match &header.adjustments {
        AdjustmentPolicy::None => Adjusted {
            cost: original,
            discount: Discount::default(),
            margin: Margin::default(),
        },
        AdjustmentPolicy::Apply {
            provider,
            model,
            region,
        } => adjust(
            source.discounts(),
            source.margins(),
            original,
            &AdjustmentKey {
                provider: provider.as_deref(),
                model: model.as_deref().or(receipt
                    .candidate
                    .as_ref()
                    .map(|candidate| &*candidate.model)),
                region: region.as_deref(),
            },
        ),
    };
    Receipt {
        discount,
        margin,
        total: cost,
        ..receipt
    }
}
