//! The `guardrail` kind, a port of `bedrock_guardrail_cost_by_unit` and `guardrail_cost_total`
//! (`litellm/cost/shared/guardrail_cost.py`): each usage counter a guardrail reported bills at the row's price for
//! that unit, and a unit the row does not price is free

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
    /// Billable units in the order the guardrail reported them. Python sums the counters in that order, and the
    /// last bit of the total depends on it
    pub usage_units: Vec<UnitUsage>,
}

/// One usage counter of a guardrail, such as `contentPolicyUnits`
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct UnitUsage {
    pub unit: Box<str>,
    pub units: u64,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &GuardrailQuery) -> PriceOutcome {
    metered::price(source, &query.header, Kind::Guardrail, |_, _| {
        Billed::Summed(
            query
                .usage_units
                .iter()
                .map(|usage| {
                    Charge::prompt(
                        Meter::Guardrail(GuardrailUnit::new(&usage.unit)),
                        Quantity::Count(usage.units),
                    )
                })
                .collect(),
        )
    })
}

/// What an Azure Prompt Shield call costs from its text record count: nothing on the free tier, the configured
/// price per 1,000 records otherwise. `None` where no price is configured, so the call is tracked without a cost
pub fn prompt_shield_cost(
    text_records: f64,
    free_tier: bool,
    price_per_1000: Option<f64>,
) -> Option<f64> {
    if free_tier {
        return Some(0.0);
    }
    price_per_1000.map(|price| text_records * price / 1000.0)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{GuardrailQuery, UnitUsage, price};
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
                .map(|(name, units)| UnitUsage {
                    unit: (*name).into(),
                    units: *units,
                })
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

    #[rstest]
    #[case::the_free_tier_is_free(true, Some(0.75), Some(0.0))]
    #[case::a_configured_price_bills_per_thousand(false, Some(0.75), Some(1.5))]
    #[case::no_price_tracks_usage_only(false, None, None)]
    fn a_prompt_shield_call_bills_its_text_records(
        #[case] free_tier: bool,
        #[case] price: Option<f64>,
        #[case] expected: Option<f64>,
    ) {
        assert_eq!(
            super::prompt_shield_cost(2000.0, free_tier, price),
            expected
        );
    }
}
