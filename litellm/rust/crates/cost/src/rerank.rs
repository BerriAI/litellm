//! The `rerank` kind, a port of the rule every rerank provider shares (`calculate_rerank_cost`,
//! `llms/base_llm/rerank/transformation.py`), which `rerank_cost` (`litellm/cost/rerank/calculator.py`) calls.
//! Search units bill at the query rate, and a row without one bills the input tokens. A response that reports no
//! billed units is free

use crate::metered::{self, Billed, Charge};
use crate::price::{InputUnit, Meter};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

const QUERY: Meter = Meter::Input(InputUnit::Query { over_results: None });

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct RerankQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// `meta.billed_units` of the response, `None` when the response is not a rerank response
    #[cfg_attr(feature = "serde", serde(default))]
    pub billed_units: Option<RerankBilledUnits>,
}

/// `RerankBilledUnits`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct RerankBilledUnits {
    #[cfg_attr(feature = "serde", serde(default))]
    pub search_units: Option<u64>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub input_tokens: Option<u64>,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &RerankQuery) -> PriceOutcome {
    metered::price(source, &query.header, Kind::Rerank, |_, quote| {
        let Some(units) = query.billed_units else {
            return Billed::Charges(Vec::new());
        };
        let charge = match (units.search_units, units.input_tokens) {
            (Some(searches), _) if quote.rate(&QUERY).is_some() => {
                Some(Charge::prompt(QUERY, Quantity::Count(searches)))
            }
            (_, Some(tokens)) if quote.rate(&Meter::TEXT_INPUT).is_some() => {
                Some(Charge::prompt(Meter::TEXT_INPUT, Quantity::Count(tokens)))
            }
            _ => None,
        };
        Billed::Charges(charge.into_iter().collect())
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{QUERY, RerankBilledUnits, RerankQuery, price};
    use crate::price::Meter;
    use crate::query::Provider;
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    #[rstest]
    #[case::search_units_at_the_query_rate(&[(QUERY, 0.002)], Some((Some(3), Some(100))), 0.006)]
    #[case::tokens_when_the_row_has_no_query_rate(&[(Meter::TEXT_INPUT, 0.5)], Some((Some(3), Some(100))), 50.0)]
    #[case::tokens_when_no_search_units(&[(QUERY, 0.002), (Meter::TEXT_INPUT, 0.5)], Some((None, Some(4))), 2.0)]
    #[case::no_billed_units_is_free(&[(QUERY, 0.002)], None, 0.0)]
    #[case::nothing_the_row_prices_is_free(&[(QUERY, 0.002)], Some((None, Some(4))), 0.0)]
    fn bills_search_units_then_tokens(
        #[case] rates: &[(Meter, f64)],
        #[case] units: Option<(Option<u64>, Option<u64>)>,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("cohere/rerank-v3.5", unit_row(rates));
        let query = RerankQuery {
            header: header(vec![candidate(
                Provider::Other("cohere".into()),
                "cohere/rerank-v3.5",
            )]),
            billed_units: units.map(|(search_units, input_tokens)| RerankBilledUnits {
                search_units,
                input_tokens,
            }),
        };
        assert_eq!(total_of(price(&source, &query)), expected);
    }
}
