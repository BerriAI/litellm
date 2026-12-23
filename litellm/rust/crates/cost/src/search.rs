//! The `search` kind, a port of `search_cost` (`litellm/cost/search/calculator.py`) and the Parallel AI rule
//! beside it. A call bills its queries at the row's query rate, or at the tier the requested result count picks
//! when the row lists `tiered_pricing`, plus results past the included ones at `cost_per_additional_result`.
//! Which row a search mode names (Tavily `search_depth`, Linkup `depth`, Parallel AI `mode`) is the caller's
//! candidate order

use std::num::NonZeroU64;

use crate::metered::{self, Billed, Charge};
use crate::money::UnitPrice;
use crate::price::{Feature, InputUnit, Meter, Prices};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

const QUERY: Meter = Meter::Input(InputUnit::Query { over_results: None });
const ADDITIONAL_RESULT: Meter = Meter::Feature(Feature::AdditionalResult);
/// `max_results` when the request names none
const DEFAULT_MAX_RESULTS: u64 = 10;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct SearchQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// Queries the request sent, 1 unless `query` was a list
    pub queries: u64,
    /// `max_results` as the request wrote it
    #[cfg_attr(feature = "serde", serde(default))]
    pub max_results: Option<u64>,
    /// Results past the ones the query price includes
    #[cfg_attr(feature = "serde", serde(default))]
    pub additional_results: u64,
    /// The deployment's `input_cost_per_query`, which wins over every row
    #[cfg_attr(feature = "serde", serde(default))]
    pub configured_cost_per_query: Option<UnitPrice>,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &SearchQuery) -> PriceOutcome {
    if let Some(rate) = query.configured_cost_per_query {
        return metered::stated(source, &query.header, rate * Quantity::Count(query.queries));
    }
    metered::price(source, &query.header, Kind::Search, |prices, _| {
        let meter = tier(prices, query.max_results.unwrap_or(DEFAULT_MAX_RESULTS)).unwrap_or(QUERY);
        Billed::Charges(
            [
                Some(Charge::prompt(meter, Quantity::Count(query.queries))),
                (query.additional_results > 0).then(|| {
                    Charge::prompt(ADDITIONAL_RESULT, Quantity::Count(query.additional_results))
                }),
            ]
            .into_iter()
            .flatten()
            .collect(),
        )
    })
}

/// The result tier `max_results` falls in, the highest one when it is past every tier. `None` for a flat row
fn tier(prices: &Prices, max_results: u64) -> Option<Meter> {
    let starts: Vec<NonZeroU64> = prices
        .iter()
        .filter_map(|(price, _)| match price.meter {
            Meter::Input(InputUnit::Query { over_results }) => over_results,
            _ => None,
        })
        .collect();
    let highest = starts.iter().copied().max()?;
    let reached = starts
        .iter()
        .copied()
        .filter(|over| over.get() < max_results)
        .max();
    let first_tier_reached =
        max_results >= 1 && prices.iter().any(|(price, _)| price.meter == QUERY);
    match reached {
        Some(over) => Some(Meter::Input(InputUnit::Query {
            over_results: Some(over),
        })),
        None if first_tier_reached => None,
        None => Some(Meter::Input(InputUnit::Query {
            over_results: Some(highest),
        })),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use rstest::rstest;

    use super::{ADDITIONAL_RESULT, QUERY, SearchQuery, price};
    use crate::money::UnitPrice;
    use crate::price::{InputUnit, Meter};
    use crate::query::{AdjustmentPolicy, Header, Provider};
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn over(results: u64) -> Meter {
        Meter::Input(InputUnit::Query {
            over_results: NonZeroU64::new(results),
        })
    }

    fn exa() -> Header {
        header(vec![candidate(
            Provider::Other("exa_ai".into()),
            "exa_ai/search",
        )])
    }

    fn query(queries: u64, max_results: Option<u64>, additional_results: u64) -> SearchQuery {
        SearchQuery {
            header: exa(),
            queries,
            max_results,
            additional_results,
            configured_cost_per_query: None,
        }
    }

    #[rstest]
    #[case::one_query(1, None, 0, 0.005)]
    #[case::a_list_of_queries(3, None, 0, 0.015)]
    #[case::results_past_the_included_ones(1, None, 4, 0.009)]
    fn flat_rows_bill_each_query(
        #[case] queries: u64,
        #[case] max_results: Option<u64>,
        #[case] additional: u64,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row(
            "exa_ai/search",
            unit_row(&[(QUERY, 0.005), (ADDITIONAL_RESULT, 0.001)]),
        );
        let total = total_of(price(&source, &query(queries, max_results, additional)));
        assert!((total - expected).abs() < 1e-12, "{total} != {expected}");
    }

    #[rstest]
    #[case::default_ten_results_is_the_first_tier(None, 0.005)]
    #[case::top_of_the_first_tier(Some(25), 0.005)]
    #[case::second_tier(Some(26), 0.025)]
    #[case::past_every_tier_bills_the_last(Some(500), 0.125)]
    #[case::below_every_tier_bills_the_last(Some(0), 0.125)]
    fn tiered_rows_bill_the_tier_max_results_picks(
        #[case] max_results: Option<u64>,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row(
            "exa_ai/search",
            unit_row(&[(QUERY, 0.005), (over(25), 0.025), (over(100), 0.125)]),
        );
        assert_eq!(
            total_of(price(&source, &query(1, max_results, 0))),
            expected
        );
    }

    #[rstest]
    fn a_deployment_query_rate_wins_over_the_row() {
        let source = TestSource::with_row("exa_ai/search", unit_row(&[(QUERY, 0.005)]));
        let configured = SearchQuery {
            configured_cost_per_query: UnitPrice::new(0.5),
            ..query(2, None, 0)
        };
        assert_eq!(total_of(price(&source, &configured)), 1.0);
    }

    #[rstest]
    fn the_discount_is_keyed_on_the_call_provider() {
        let source = TestSource::with_row("exa_ai/search", unit_row(&[(QUERY, 0.5)]))
            .with_discounts(&[("exa_ai", 0.5)]);
        let discounted = SearchQuery {
            header: Header {
                adjustments: AdjustmentPolicy::Apply {
                    provider: Some("exa_ai".into()),
                    model: None,
                    region: None,
                },
                ..exa()
            },
            ..query(2, None, 0)
        };
        assert_eq!(total_of(price(&source, &discounted)), 0.5);
    }
}
