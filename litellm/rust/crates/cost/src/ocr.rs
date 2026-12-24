//! The `ocr` kind, a port of `ocr_cost` (`litellm/cost/ocr/calculator.py`). Credits bill first when the row prices
//! them, otherwise pages at the page rate plus annotated pages at the annotation rate, which borrows the page rate.
//! Each price is read from the deployment's row first and the catalog row second, and `ocr_batch_cost` reads each
//! row's batch price before its online one

use crate::metered::{self, Charge};
use crate::price::{Channel, Feature, Meter, Price, Prices, When};
use crate::priced::Quantity;
use crate::query::{Header, Kind, PriceSource};
use crate::quote::Rate;
use crate::receipt::{PriceOutcome, Unpriced};
use crate::row::{LoweredRow, RowSource};

const PAGE: Meter = Meter::Feature(Feature::OcrPage);
const CREDIT: Meter = Meter::Feature(Feature::OcrCredit);
const ANNOTATION: Meter = Meter::Feature(Feature::AnnotationPage);

/// One OCR response's `usage_info`
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct OcrQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// `pages_processed`, `None` when the provider reported none
    #[cfg_attr(feature = "serde", serde(default))]
    pub pages_processed: Option<u64>,
    /// `pages_processed_annotation`
    #[cfg_attr(feature = "serde", serde(default))]
    pub annotation_pages: u64,
    /// Credits the provider billed, for rows priced per credit. A count that is not a whole number answers `NotPorted`, so Python bills the fraction
    #[cfg_attr(feature = "serde", serde(default))]
    pub credits: Option<f64>,
    /// A batch output line, priced by `ocr_batch_cost`
    #[cfg_attr(feature = "serde", serde(default))]
    pub batch: bool,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &OcrQuery) -> PriceOutcome {
    let header = &query.header;
    if header.reported.is_some() {
        return Unpriced::NotPorted(Kind::Ocr).into();
    }
    let deployment = match &header.source {
        PriceSource::FlatPerToken(_) | PriceSource::PerSecond { .. } => {
            return Unpriced::NotPorted(Kind::Ocr).into();
        }
        PriceSource::Row { row: at, .. } => match source.row(at) {
            Some(row) => Some((at, row)),
            None => return no_row(header),
        },
        PriceSource::Catalog => None,
    };
    header
        .candidates
        .iter()
        .find_map(|candidate| {
            let published = source
                .resolve(candidate)
                .and_then(|at| Some((source.row(&at)?, at)));
            let at = match (deployment, &published) {
                (Some((at, _)), _) => at,
                (None, Some((_, at))) => at,
                (None, None) => return None,
            };
            let layers: Vec<&Prices> = deployment
                .map(|(_, row)| row.prices().flat())
                .into_iter()
                .chain(published.iter().map(|(row, _)| row.prices().flat()))
                .collect();
            let charges = match query.batch {
                true => batch_charges(query),
                false => charges(query, |meter| rate(&layers, meter, false).is_some())?,
            };
            let billed = charges
                .into_iter()
                .map(|charge| {
                    let own = rate(&layers, &charge.meter, query.batch);
                    let found = own.or_else(|| {
                        let borrowed = charge.fallback.as_ref()?;
                        Some(Rate {
                            fallback_from: Some(borrowed.clone()),
                            ..rate(&layers, borrowed, query.batch)?
                        })
                    });
                    (charge, found)
                })
                .collect();
            let receipt = metered::layered_receipt(header, candidate, at, billed);
            Some(metered::settled(source, header, receipt).into())
        })
        .unwrap_or_else(|| no_row(header))
}

fn no_row(header: &Header) -> PriceOutcome {
    Unpriced::NoRow {
        tried: header.candidates.clone(),
    }
    .into()
}

/// `layered_ocr_pricing` and `ocr_batch_cost`: the first layer that lists the meter prices it, and a batch reads
/// each layer's batch price before its online one
fn rate(layers: &[&Prices], meter: &Meter, batch: bool) -> Option<Rate> {
    layers.iter().find_map(|prices| {
        let listed = |channel| {
            prices.get(&Price {
                meter: meter.clone(),
                channel,
                when: When::default(),
            })
        };
        let unit_price = batch
            .then(|| listed(Channel::Batch))
            .flatten()
            .or_else(|| listed(Channel::Online))?;
        Some(Rate {
            unit_price,
            fallback_from: None,
        })
    })
}

/// The credits a call is billed for: the fraction the provider reported, and nothing for a count below zero or one
/// that is not a number
fn billed_credits(credits: f64) -> Quantity {
    Quantity::Fraction(if credits.is_finite() {
        credits.max(0.0)
    } else {
        0.0
    })
}

/// `None` where `ocr_cost` raises, on a page-priced row whose response reports no pages
fn charges(query: &OcrQuery, priced: impl Fn(&Meter) -> bool) -> Option<Vec<Charge>> {
    if let (Some(credits), true) = (query.credits, priced(&CREDIT)) {
        return Some(vec![Charge::prompt(CREDIT, billed_credits(credits))]);
    }
    let annotated = query.annotation_pages > 0 && (priced(&ANNOTATION) || priced(&PAGE));
    match query.pages_processed {
        None if !annotated && !priced(&CREDIT) && priced(&PAGE) => None,
        None if !annotated => Some(Vec::new()),
        _ if !annotated && !priced(&PAGE) => Some(Vec::new()),
        pages => Some(
            [
                (pages.unwrap_or(0) > 0)
                    .then(|| Charge::prompt(PAGE, Quantity::Count(pages.unwrap_or(0)))),
                annotated.then(|| page_borrowing_annotation(query)),
            ]
            .into_iter()
            .flatten()
            .collect(),
        ),
    }
}

/// `ocr_batch_cost` never raises and never bills credits
fn batch_charges(query: &OcrQuery) -> Vec<Charge> {
    vec![
        Charge::prompt(PAGE, Quantity::Count(query.pages_processed.unwrap_or(0))),
        page_borrowing_annotation(query),
    ]
}

fn page_borrowing_annotation(query: &OcrQuery) -> Charge {
    Charge::prompt(ANNOTATION, Quantity::Count(query.annotation_pages)).or_rate_of(PAGE)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{ANNOTATION, CREDIT, OcrQuery, PAGE, price};
    use crate::price::{Meter, ServiceTier};
    use crate::query::Provider;
    use crate::receipt::{PriceOutcome, Unpriced};
    use crate::testing::{BASE, TestRow, TestSource, candidate, header, prices};

    fn total(
        rates: &[(Meter, f64)],
        pages: Option<u64>,
        annotated: u64,
        credits: Option<f64>,
    ) -> PriceOutcome {
        let rates: Vec<_> = rates
            .iter()
            .map(|(meter, rate)| (meter.clone(), ServiceTier::Standard, BASE, *rate))
            .collect();
        let source = TestSource::with_row(
            "mistral/ocr",
            TestRow {
                prices: prices(&rates),
                ..TestRow::default()
            },
        );
        price(
            &source,
            &OcrQuery {
                header: header(vec![candidate(
                    Provider::Other("mistral".into()),
                    "mistral/ocr",
                )]),
                pages_processed: pages,
                annotation_pages: annotated,
                credits,
                batch: false,
            },
        )
    }

    #[rstest]
    #[case::pages_at_the_page_rate(&[(PAGE, 0.5)], Some(4), 0, None, 2.0)]
    #[case::credits_win_over_pages(&[(PAGE, 0.5), (CREDIT, 0.25)], Some(4), 0, Some(2.0), 0.5)]
    #[case::credits_without_a_credit_rate_bill_pages(&[(PAGE, 0.5)], Some(4), 0, Some(2.0), 2.0)]
    #[case::annotation_has_its_own_rate(&[(PAGE, 0.5), (ANNOTATION, 2.0)], Some(4), 3, None, 8.0)]
    #[case::annotation_borrows_the_page_rate(&[(PAGE, 0.5)], Some(4), 2, None, 3.0)]
    #[case::annotation_alone_bills_without_pages(&[(ANNOTATION, 2.0)], None, 3, None, 6.0)]
    #[case::no_page_rate_is_free(&[], Some(4), 0, None, 0.0)]
    #[case::no_pages_on_a_credit_row_is_free(&[(PAGE, 0.5), (CREDIT, 0.25)], None, 0, None, 0.0)]
    fn bills_pages_credits_and_annotations(
        #[case] rates: &[(Meter, f64)],
        #[case] pages: Option<u64>,
        #[case] annotated: u64,
        #[case] credits: Option<f64>,
        #[case] expected: f64,
    ) {
        let PriceOutcome::Priced(receipt) = total(rates, pages, annotated, credits) else {
            panic!("expected a priced OCR call");
        };
        assert_eq!(receipt.total, expected);
    }

    #[rstest]
    #[case::half_a_credit(0.5, 0.125)]
    #[case::a_credit_and_a_half(1.5, 0.375)]
    #[case::negative(-1.0, 0.0)]
    #[case::not_a_number(f64::NAN, 0.0)]
    fn bills_the_fraction_of_a_credit_and_nothing_for_a_count_below_zero(
        #[case] credits: f64,
        #[case] expected: f64,
    ) {
        let PriceOutcome::Priced(receipt) =
            total(&[(PAGE, 0.5), (CREDIT, 0.25)], Some(1), 0, Some(credits))
        else {
            panic!("expected a priced OCR call");
        };
        assert_eq!(receipt.total, expected);
    }

    #[rstest]
    fn a_page_priced_row_without_reported_pages_does_not_price() {
        assert!(matches!(
            total(&[(PAGE, 0.5)], None, 0, None),
            PriceOutcome::Unpriced(Unpriced::NoRow { .. })
        ));
    }
}
