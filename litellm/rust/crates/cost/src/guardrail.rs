//! The `guardrail` kind, a port of `bedrock_guardrail_cost_by_unit` and `guardrail_cost_total`
//! (`litellm/cost/shared/guardrail_cost.py`): each usage counter a guardrail reported bills at the row's price for
//! that unit, and a unit the row does not price is free

use std::collections::BTreeMap;

use crate::metered::{self, Billed, Charge};
use crate::price::{GuardrailUnit, Meter};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct GuardrailQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// Billable units by the counter the guardrail reported them under, such as `contentPolicyUnits`
    pub usage_units: BTreeMap<Box<str>, u64>,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &GuardrailQuery) -> PriceOutcome {
    metered::price(source, &query.header, Kind::Guardrail, |_, _| {
        Billed::Charges(
            query
                .usage_units
                .iter()
                .map(|(unit, units)| {
                    Charge::prompt(
                        Meter::Guardrail(GuardrailUnit::new(unit)),
                        Quantity::Count(*units),
                    )
                })
                .collect(),
        )
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{GuardrailQuery, price};
    use crate::price::{GuardrailUnit, Meter};
    use crate::query::Provider;
    use crate::receipt::PriceOutcome;
    use crate::testing::{TestSource, candidate, header, unit_row};

    fn unit(counter: &str) -> Meter {
        Meter::Guardrail(GuardrailUnit::new(counter))
    }

    #[rstest]
    #[case::one_unit(&[("contentPolicyUnits", 4)], 1.0, 0)]
    #[case::units_add_up(&[("contentPolicyUnits", 4), ("topicPolicyUnits", 2)], 2.0, 0)]
    #[case::an_unpriced_unit_is_free(&[("contentPolicyUnits", 4), ("wordPolicyUnits", 9)], 1.0, 1)]
    #[case::no_usage(&[], 0.0, 0)]
    fn bills_each_unit_the_row_prices(
        #[case] usage: &[(&str, u64)],
        #[case] expected: f64,
        #[case] unpriced_units: usize,
    ) {
        let source = TestSource::with_row(
            "bedrock/guardrail/us-east-1",
            unit_row(&[
                (unit("contentPolicyUnits"), 0.25),
                (unit("topicPolicyUnits"), 0.5),
            ]),
        );
        let query = GuardrailQuery {
            header: header(vec![candidate(
                Provider::Bedrock,
                "bedrock/guardrail/us-east-1",
            )]),
            usage_units: usage
                .iter()
                .map(|(name, units)| ((*name).into(), *units))
                .collect(),
        };
        let PriceOutcome::Priced(receipt) = price(&source, &query) else {
            panic!("expected a priced guardrail call");
        };
        assert_eq!(
            (receipt.total, receipt.defaulted_to_zero.len()),
            (expected, unpriced_units)
        );
    }
}
