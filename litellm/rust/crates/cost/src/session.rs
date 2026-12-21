//! The `session` kind: the Live voice line of a realtime session, a port of `live_voice_cost` in
//! `litellm/cost/realtime/calculator.py`. The session time bills at the `input_cost_per_second` of the first candidate
//! whose row declares one, as the row states it, with no tier, off-peak window or uplift. Discount and margin apply
//! as the query asks

use crate::money::Usd;
use crate::price::{InputUnit, Meter, Price};
use crate::priced::{Line, Quantity, Side};
use crate::query::{Kind, PriceSource, SessionQuery};
use crate::receipt::{PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowSource};
use crate::tokens::apply_adjustments;

const PER_SECOND: Meter = Meter::Input(InputUnit::Second);

pub(crate) fn price<S: RowSource>(source: &S, query: &SessionQuery) -> PriceOutcome {
    let header = &query.header;
    if header.reported.is_some() || header.source != PriceSource::Catalog {
        return Unpriced::NotPorted(Kind::Session).into();
    }
    let quantity = Quantity::Duration(query.live_voice);
    header
        .candidates
        .iter()
        .find_map(|candidate| {
            let at = source.resolve(candidate)?;
            let rate = source
                .row(&at)?
                .prices()
                .flat()
                .get(&Price::online(PER_SECOND, Default::default()))?;
            let amount = rate * quantity;
            let receipt = Receipt {
                candidate: Some(candidate.clone()),
                row: Some(at),
                lines: vec![Line {
                    meter: PER_SECOND,
                    quantity,
                    unit_price: rate,
                    amount,
                    fallback_from: None,
                    side: Side::Prompt,
                }],
                defaulted_to_zero: Vec::new(),
                rates: None,
                prompt: Usd::ZERO,
                completion: Usd::ZERO,
                tools: Usd::ZERO,
                additional: amount,
                discount: Default::default(),
                margin: Default::default(),
                breakdown: Default::default(),
                cache_savings: None,
                basis: header.basis.clone(),
                total: 0.0,
            };
            Some(apply_adjustments(source, &header.adjustments, candidate, receipt).into())
        })
        .unwrap_or_else(|| {
            Unpriced::NoRow {
                tried: header.candidates.clone(),
            }
            .into()
        })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rstest::rstest;

    use super::*;
    use crate::price::{Adjustments, ServiceTier, Uplift};
    use crate::query::{AdjustmentPolicy, Header, Provider, ReportedCost};
    use crate::testing::{BASE, TestRow, TestSource, basis, candidate, prices, text_row};

    fn per_second_row(rate: f64) -> TestRow {
        TestRow {
            prices: prices(&[(PER_SECOND, ServiceTier::Standard, BASE, rate)]),
            ..TestRow::default()
        }
    }

    fn query(candidates: &[&str], seconds: f64) -> SessionQuery {
        SessionQuery {
            header: Header {
                candidates: candidates
                    .iter()
                    .map(|model| candidate(Provider::Other("openai".to_owned()), model))
                    .collect(),
                source: PriceSource::Catalog,
                basis: basis(),
                adjustments: AdjustmentPolicy::Apply {
                    provider: Some("openai".into()),
                    model: None,
                    region: None,
                },
                reported: None,
            },
            live_voice: Duration::from_secs_f64(seconds),
        }
    }

    fn priced(outcome: PriceOutcome) -> Receipt {
        match outcome {
            PriceOutcome::Priced(receipt) => *receipt,
            other => panic!("expected a price, got {other:?}"),
        }
    }

    #[rstest]
    fn session_time_bills_at_the_per_second_rate() {
        let source = TestSource::with_row("gpt-live-1", per_second_row(0.5));

        let receipt = priced(price(&source, &query(&["gpt-live-1"], 12.0)));

        assert_eq!(receipt.total, 6.0);
        assert_eq!(receipt.additional, Usd::new(6.0).unwrap());
        assert_eq!(receipt.token_subtotal(), Usd::ZERO);
    }

    #[rstest]
    #[case::first_with_a_rate(&["custom", "gpt-live-1"], "gpt-live-1")]
    #[case::earlier_wins(&["deployment", "gpt-live-1"], "deployment")]
    #[case::unknown_name_skipped(&["unknown", "gpt-live-1"], "gpt-live-1")]
    fn the_first_candidate_with_a_per_second_rate_prices(
        #[case] candidates: &[&str],
        #[case] priced_by: &str,
    ) {
        let source = TestSource::with_row("custom", text_row(1.0, 1.0))
            .and_row("deployment", per_second_row(2.0))
            .and_row("gpt-live-1", per_second_row(0.5));

        let receipt = priced(price(&source, &query(candidates, 2.0)));

        assert_eq!(
            receipt.candidate.map(|candidate| candidate.model),
            Some(priced_by.into())
        );
    }

    #[rstest]
    fn no_candidate_with_a_rate_is_left_to_the_caller() {
        let source = TestSource::with_row("gpt-live-1", text_row(1.0, 1.0));
        let query = query(&["gpt-live-1"], 2.0);

        assert_eq!(
            price(&source, &query),
            Unpriced::NoRow {
                tried: vec![candidate(
                    Provider::Other("openai".to_owned()),
                    "gpt-live-1"
                )]
            }
            .into()
        );
    }

    #[rstest]
    fn uplifts_never_reach_the_voice_line() {
        let row = TestRow {
            adjustments: Adjustments::new([(
                Uplift::Residency(crate::price::Residency::Eu),
                crate::money::Multiplier::new(1.1).unwrap(),
            )]),
            ..per_second_row(1.0)
        };
        let source = TestSource::with_row("gpt-live-1", row);
        let query = SessionQuery {
            header: Header {
                basis: crate::query::Basis {
                    data_residency: Some(crate::query::DataResidency::Eu),
                    ..basis()
                },
                ..query(&["gpt-live-1"], 3.0).header
            },
            ..query(&["gpt-live-1"], 3.0)
        };

        assert_eq!(priced(price(&source, &query)).total, 3.0);
    }

    #[rstest]
    fn the_discount_applies_to_the_voice_line() {
        let source = TestSource::with_row("gpt-live-1", per_second_row(1.0))
            .with_discounts(&[("openai", 0.25)]);

        assert_eq!(
            priced(price(&source, &query(&["gpt-live-1"], 4.0))).total,
            3.0
        );
    }

    #[rstest]
    #[case::reported(Some(ReportedCost { source: "usage.cost".into(), usd: 1.0 }), PriceSource::Catalog)]
    #[case::per_second_override(None, PriceSource::PerSecond { rate: crate::money::UnitPrice::new(1.0).unwrap() })]
    fn a_stated_or_custom_cost_is_left_to_the_caller(
        #[case] reported: Option<ReportedCost>,
        #[case] source_kind: PriceSource,
    ) {
        let source = TestSource::with_row("gpt-live-1", per_second_row(1.0));
        let base = query(&["gpt-live-1"], 1.0);
        let query = SessionQuery {
            header: Header {
                reported,
                source: source_kind,
                ..base.header
            },
            ..base
        };

        assert_eq!(
            price(&source, &query),
            Unpriced::NotPorted(Kind::Session).into()
        );
    }
}
