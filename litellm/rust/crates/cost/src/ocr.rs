//! The `ocr` kind: an OCR call billed by the pages it processed and annotated, or by the credits its provider charged,
//! a port of `ocr_cost` and, for a line of a batch output file, `ocr_batch_cost` (`cost_calculator.py`). Each rate comes
//! from the first row of the `Layered` source that prices it on the call's channel or online, at the first of those the
//! row lists. So a call's own price overrides the catalog row one rate at a time, and a batch line reads its row's
//! `_batches` price, else that row's online one, never another row's. A rate the call needs and no row prices bills
//! 0.0 and is listed in `defaulted_to_zero`, as Python returns 0.0 with a warning, except a page price with no page
//! count, where Python raises
//! from one row: a per-call row over its catalog row, or whichever one exists. A batch line reads the row's `_batches`
//! price, then its online one. A rate the call needs and no row prices bills 0.0 and is listed in `defaulted_to_zero`,
//! as Python returns 0.0 with a warning, except a page price with no page count, where Python raises

use crate::adjust::{Discount, Margin};
use crate::money::{UnitPrice, Usd};
use crate::price::{Channel, InputUnit, Meter, Price, Prices, When};
use crate::priced::{Line, Quantity, Side};
use crate::query::{Header, Kind, PriceSource};
use crate::receipt::{Breakdown, PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowRef, RowSource};
use crate::tokens::apply_adjustments;

const PAGE: Meter = Meter::Input(InputUnit::OcrPage);
const ANNOTATION_PAGE: Meter = Meter::Input(InputUnit::AnnotationPage);
const CREDIT: Meter = Meter::Input(InputUnit::OcrCredit);

/// What an OCR response reported in its `usage_info`, and the channel it was served through
pub(crate) struct OcrUsed {
    pub pages: Option<u64>,
    pub annotation_pages: u64,
    pub credits: Option<f64>,
    pub channel: Channel,
}

/// The channels whose prices a call on `channel` reads, in order: its own, then the online one
fn read_order(channel: Channel) -> &'static [Channel] {
    match channel {
        Channel::Online => &[Channel::Online],
        Channel::Batch => &[Channel::Batch, Channel::Online],
        Channel::Decisions => &[Channel::Decisions, Channel::Online],
    }
}

/// Whether `prices` lists an OCR price a call on `channel` reads, which decides whether a catalog row can price it
pub(crate) fn lists_a_price(prices: &Prices, channel: Channel) -> bool {
    let channels = read_order(channel);
    prices.iter().any(|(price, _)| {
        [PAGE, ANNOTATION_PAGE, CREDIT].contains(&price.meter)
            && price.when == When::default()
            && channels.contains(&price.channel)
    })
}

pub(crate) fn price<S: RowSource>(source: &S, header: &Header, used: &OcrUsed) -> PriceOutcome {
    let at = match &header.source {
        PriceSource::Row { row, .. } => Some(row.clone()),
        PriceSource::Catalog => header
            .candidates
            .first()
            .and_then(|candidate| source.resolve(candidate)),
        _ => return Unpriced::NotPorted(Kind::Ocr).into(),
    };
    let prices = at
        .as_ref()
        .and_then(|at| source.row(at))
        .map(|row| row.prices().flat());
    let channels = read_order(used.channel);
    let rate = |meter: Meter| {
        let prices = prices?;
        let at = at.as_ref()?;
        let rate = channels
            .iter()
            .find_map(|channel| rate_in(prices, meter.clone(), *channel))?;
        Some((at.clone(), rate))
    };
    let credit = rate(CREDIT);
    let page = rate(PAGE);
    let annotation = rate(ANNOTATION_PAGE).or_else(|| page.clone());
    let pages = match used.channel {
        Channel::Online => used.pages,
        Channel::Batch | Channel::Decisions => Some(used.pages.unwrap_or(0)),
    };
    let billed = match (used.credits, credit) {
        (Some(credits), Some((at, rate))) => {
            Billed::lines(at, [(CREDIT, Quantity::Units(credits), rate)])
        }
        (_, credit) => {
            let billable_annotation = annotation.is_some() && used.annotation_pages > 0;
            match (pages, &page) {
                (None, Some(_)) if !billable_annotation && credit.is_none() => {
                    return Unpriced::MissingUsage { meter: PAGE }.into();
                }
                (None, _) | (_, None) if !billable_annotation => Billed::zero(PAGE, pages),
                (pages, _) => {
                    let pages_line = page.as_ref().map(|(at, rate)| {
                        (
                            at.clone(),
                            (PAGE, Quantity::Count(pages.unwrap_or(0)), *rate),
                        )
                    });
                    let annotation_line = annotation.as_ref().map(|(at, rate)| {
                        let pages = Quantity::Count(used.annotation_pages);
                        (at.clone(), (ANNOTATION_PAGE, pages, *rate))
                    });
                    let at = pages_line
                        .as_ref()
                        .or(annotation_line.as_ref())
                        .map(|(at, _)| at.clone());
                    Billed {
                        row: at,
                        lines: pages_line
                            .into_iter()
                            .chain(annotation_line)
                            .map(|(_, line)| line)
                            .filter(|(_, quantity, _)| !quantity.is_zero())
                            .map(line)
                            .collect(),
                        defaulted_to_zero: if page.is_none()
                            && used.pages.is_some_and(|pages| pages > 0)
                        {
                            vec![PAGE]
                        } else {
                            Vec::new()
                        },
                    }
                }
            }
        }
    };
    let total = billed
        .lines
        .iter()
        .fold(Usd::ZERO, |sum, line| sum + line.amount);
    let Some(candidate) = header.candidates.first() else {
        return Unpriced::NoRow { tried: Vec::new() }.into();
    };
    let receipt = Receipt {
        candidate: Some(candidate.clone()),
        row: billed.row,
        lines: billed.lines,
        defaulted_to_zero: billed.defaulted_to_zero,
        rates: None,
        prompt: total,
        completion: Usd::ZERO,
        tools: Usd::ZERO,
        additional: Usd::ZERO,
        discount: Discount::default(),
        margin: Margin::default(),
        breakdown: Breakdown::default(),
        cache_savings: None,
        basis: header.basis.clone(),
        total: 0.0,
    };
    apply_adjustments(source, header, candidate, receipt).into()
}

/// The online price of `meter` at the base band, the plain key Python reads
fn rate_in(prices: &Prices, meter: Meter, channel: Channel) -> Option<UnitPrice> {
    prices.get(&Price {
        meter,
        channel,
        when: When::default(),
    })
}

fn line((meter, quantity, unit_price): (Meter, Quantity, UnitPrice)) -> Line {
    Line {
        meter,
        quantity,
        unit_price,
        amount: unit_price * quantity,
        fallback_from: None,
        side: Side::Prompt,
    }
}

/// The lines of one OCR call and the row their rates came from
struct Billed {
    row: Option<RowRef>,
    lines: Vec<Line>,
    defaulted_to_zero: Vec<Meter>,
}

impl Billed {
    fn lines<const N: usize>(row: RowRef, lines: [(Meter, Quantity, UnitPrice); N]) -> Self {
        Self {
            row: Some(row),
            lines: lines.into_iter().map(line).collect(),
            defaulted_to_zero: Vec::new(),
        }
    }

    /// Nothing billed for `meter`, which the call used but no row prices
    fn zero(meter: Meter, used: Option<u64>) -> Self {
        Self {
            row: None,
            lines: Vec::new(),
            defaulted_to_zero: (used != Some(0)).then_some(meter).into_iter().collect(),
        }
    }
}
