//! The `ocr` kind, a port of `ocr_cost` (`litellm/cost/ocr/calculator.py`). Credits bill first when the row prices
//! them, otherwise pages at the page rate plus annotated pages at the annotation rate, which borrows the page rate

use crate::metered::{self, Billed, Charge};
use crate::price::{Feature, Meter};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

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
    /// Credits the provider billed, for rows priced per credit. A fraction of a credit is dropped, which Python bills
    #[cfg_attr(feature = "serde", serde(default))]
    pub credits: Option<f64>,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &OcrQuery) -> PriceOutcome {
    metered::price(source, &query.header, Kind::Ocr, |_, quote| {
        let priced = |meter: &Meter| quote.rate(meter).is_some();
        if let (Some(credits), true) = (query.credits, priced(&CREDIT)) {
            return Billed::Charges(vec![Charge::prompt(
                CREDIT,
                Quantity::Count(credits as u64),
            )]);
        }
        let annotated = query.annotation_pages > 0 && (priced(&ANNOTATION) || priced(&PAGE));
        match query.pages_processed {
            None if !annotated && !priced(&CREDIT) && priced(&PAGE) => Billed::NextCandidate,
            None if !annotated => Billed::Charges(Vec::new()),
            _ if !annotated && !priced(&PAGE) => Billed::Charges(Vec::new()),
            pages => Billed::Charges(
                [
                    (pages.unwrap_or(0) > 0)
                        .then(|| Charge::prompt(PAGE, Quantity::Count(pages.unwrap_or(0)))),
                    annotated.then(|| {
                        Charge::prompt(ANNOTATION, Quantity::Count(query.annotation_pages))
                            .or_rate_of(PAGE)
                    }),
                ]
                .into_iter()
                .flatten()
                .collect(),
            ),
        }
    })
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
    fn a_page_priced_row_without_reported_pages_does_not_price() {
        assert!(matches!(
            total(&[(PAGE, 0.5)], None, 0, None),
            PriceOutcome::Unpriced(Unpriced::NoRow { .. })
        ));
    }
}
