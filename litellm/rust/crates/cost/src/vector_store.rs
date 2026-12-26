//! The `vector_store_search` kind, a port of `vector_store_search_cost`
//! (`litellm/cost/vector_store_search/calculator.py`). A search bills one query at the query rate of the row its
//! provider names, which today is only Vertex AI Search (`vertex_ai/search_api`). A provider that prices nothing
//! sends no candidate and bills zero

use crate::metered::{self, Billed, Charge};
use crate::money::Usd;
use crate::price::{InputUnit, Meter};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

const QUERY: Meter = Meter::Input(InputUnit::Query { over_results: None });

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct VectorStoreSearchQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &VectorStoreSearchQuery) -> PriceOutcome {
    if query.header.candidates.is_empty() {
        return metered::stated(source, &query.header, Usd::ZERO);
    }
    metered::price(source, &query.header, Kind::VectorStoreSearch, |_, _| {
        Billed::Charges(vec![Charge::prompt(QUERY, Quantity::Count(1))])
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{QUERY, VectorStoreSearchQuery, price};
    use crate::price::Meter;
    use crate::query::Provider;
    use crate::receipt::{PriceOutcome, Unpriced};
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn vertex_search() -> VectorStoreSearchQuery {
        VectorStoreSearchQuery {
            header: header(vec![candidate(Provider::VertexAi, "vertex_ai/search_api")]),
        }
    }

    #[rstest]
    #[case::the_row_query_rate(&[(QUERY, 0.0015)], 0.0015)]
    #[case::a_row_without_a_query_rate_is_free(&[(Meter::TEXT_INPUT, 2.0)], 0.0)]
    fn a_search_bills_one_query(#[case] rates: &[(Meter, f64)], #[case] expected: f64) {
        let source = TestSource::with_row("vertex_ai/search_api", unit_row(rates));
        assert_eq!(total_of(price(&source, &vertex_search())), expected);
    }

    #[rstest]
    fn a_provider_that_prices_nothing_is_free() {
        let query = VectorStoreSearchQuery {
            header: header(Vec::new()),
        };
        assert_eq!(total_of(price(&TestSource::default(), &query)), 0.0);
    }

    #[rstest]
    fn a_missing_row_does_not_price() {
        assert!(matches!(
            price(&TestSource::default(), &vertex_search()),
            PriceOutcome::Unpriced(Unpriced::NoRow { .. })
        ));
    }
}
