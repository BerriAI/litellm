//! The `search` kind, a port of `search_cost` (`litellm/cost/search/calculator.py`) and the Parallel AI rule
//! beside it. A call bills its queries at the row's query rate, or at the tier the requested result count picks
//! when the row lists `tiered_pricing`, plus results past the included ones at `cost_per_additional_result`.
//! A search mode (Tavily `search_depth`, Linkup `depth`, Seltz `tier`) moves the provider's generic `search`
//! candidate to the row priced for that mode, as `_pricing_model` does. Which row a Parallel AI `mode` names is
//! the caller's candidate order

use std::num::NonZeroU64;

use crate::metered::{self, Billed, Charge};
use crate::money::{UnitPrice, Usd};
use crate::price::{Feature, InputUnit, Meter, Price, Prices, When};
use crate::priced::Quantity;
use crate::query::{Candidate, Header, Kind, Provider};
use crate::receipt::{PriceOutcome, Unpriced};
use crate::row::{LoweredRow, Provenance, RowSource};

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
    /// The mode the request asked for, or the depth Tavily picked when the request named none
    #[cfg_attr(feature = "serde", serde(default))]
    pub mode: Option<Box<str>>,
    /// `PARALLEL_AI_ADDITIONAL_RESULT_COST`, which Parallel AI bills each additional result at
    #[cfg_attr(feature = "serde", serde(default))]
    pub additional_result_default: Option<UnitPrice>,
    /// The query prices of a row the caller resolved for this call, which bill instead of any row here
    #[cfg_attr(feature = "serde", serde(default))]
    pub resolved: Option<ResolvedQueryPrices>,
}

/// One `tiered_pricing` entry of a search row as the row wrote it
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct ResultTier {
    pub max_results_range: [f64; 2],
    pub input_cost_per_query: f64,
}

/// The query prices of one row, read the way `search_provider_cost_per_query` reads them: the first tier whose
/// range holds the requested result count, the last listed tier when none does, and the flat price for a row
/// with no tiers. The tiers keep the order and the ranges the row wrote, which a lowered ladder does not
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct ResolvedQueryPrices {
    #[cfg_attr(feature = "serde", serde(default))]
    pub cost_per_query: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub tiers: Vec<ResultTier>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub requested_results: f64,
    /// What the request bills on top of its queries, as Exa's results past the included ones and summarized pages
    #[cfg_attr(feature = "serde", serde(default))]
    pub surcharges: Vec<Surcharge>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct Surcharge {
    pub units: u64,
    pub cost_per_unit: f64,
}

impl ResolvedQueryPrices {
    /// What `queries` bill: nothing at a price below zero or one that is not a number
    fn billed(&self, queries: u64) -> Usd {
        let rate = self
            .tiers
            .iter()
            .find(|tier| {
                tier.max_results_range[0] <= self.requested_results
                    && self.requested_results <= tier.max_results_range[1]
            })
            .or(self.tiers.last())
            .map_or(self.cost_per_query, |tier| tier.input_cost_per_query);
        let total = self
            .surcharges
            .iter()
            .fold(queries as f64 * rate, |total, surcharge| {
                total + surcharge.units as f64 * surcharge.cost_per_unit
            });
        Usd::new(total).unwrap_or(Usd::ZERO)
    }
}

/// `_pricing_model`: the generic `<provider>/search` name becomes `<provider>/search-<mode>` when that row exists,
/// unless the generic row was registered at runtime and the mode row was not
fn mode_candidate<S: RowSource>(
    source: &S,
    candidate: &Candidate,
    mode: &str,
) -> Option<Candidate> {
    let provider = candidate.provider.to_string();
    if !["tavily", "linkup", "seltz"].contains(&provider.as_str()) {
        return None;
    }
    let generic = format!("{provider}/search");
    if *candidate.model != *generic && *candidate.model != *format!("{provider}/{generic}") {
        return None;
    }
    let mode = match provider.as_str() {
        "seltz" => mode.trim().to_lowercase(),
        _ => mode.to_owned(),
    };
    let moded = Candidate {
        model: format!("{generic}-{mode}").into(),
        provider: candidate.provider.clone(),
    };
    let registered = |candidate: &Candidate| {
        source
            .resolve(candidate)
            .map(|at| at.provenance == Provenance::Registered)
    };
    let mode_registered = registered(&moded)?;
    let generic_registered = registered(&Candidate {
        model: generic.into(),
        provider: candidate.provider.clone(),
    })
    .unwrap_or(false);
    (!generic_registered || mode_registered).then_some(moded)
}

/// `parallel_ai_search_cost`: the row is picked by mode alone, whatever model the call names, and `queries` and
/// `additional_results` are the `sku_search` and `sku_search_additional_results` counts when the response had usage
fn parallel_ai<S: RowSource>(source: &S, query: &SearchQuery) -> PriceOutcome {
    let model = match query.mode.as_deref() {
        Some("fast") => "parallel_ai/search-fast",
        Some("turbo") => "parallel_ai/search-turbo",
        _ => "parallel_ai/search",
    };
    let candidate = Candidate {
        model: model.into(),
        provider: Provider::Other("parallel_ai".into()),
    };
    let Some(row) = source.resolve(&candidate).and_then(|at| source.row(&at)) else {
        return Unpriced::NotPorted(Kind::Search).into();
    };
    let rate = |price: Option<UnitPrice>| price.map_or(0.0, UnitPrice::get);
    let listed = row
        .prices()
        .flat()
        .get(&Price::online(QUERY, When::default()));
    let total = query.queries as f64 * rate(listed)
        + query.additional_results as f64 * rate(query.additional_result_default);
    match Usd::new(total) {
        Some(cost) => metered::stated(source, &query.header, cost),
        None => Unpriced::NotPorted(Kind::Search).into(),
    }
}

pub(crate) fn price<S: RowSource>(source: &S, query: &SearchQuery) -> PriceOutcome {
    if let Some(resolved) = &query.resolved {
        return metered::stated(source, &query.header, resolved.billed(query.queries));
    }
    if query
        .header
        .candidates
        .first()
        .is_some_and(|candidate| candidate.provider == Provider::Other("parallel_ai".into()))
    {
        return parallel_ai(source, query);
    }
    if let Some(rate) = query.configured_cost_per_query {
        return metered::stated(source, &query.header, rate * Quantity::Count(query.queries));
    }
    let header = Header {
        candidates: query
            .header
            .candidates
            .iter()
            .map(|candidate| {
                query
                    .mode
                    .as_deref()
                    .and_then(|mode| mode_candidate(source, candidate, mode))
                    .unwrap_or_else(|| candidate.clone())
            })
            .collect(),
        ..query.header.clone()
    };
    metered::price(source, &header, Kind::Search, |prices, _| {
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
    let has_first_tier = prices.iter().any(|(price, _)| price.meter == QUERY);
    match reached {
        Some(over) => Some(Meter::Input(InputUnit::Query {
            over_results: Some(over),
        })),
        None if has_first_tier => None,
        None => Some(Meter::Input(InputUnit::Query {
            over_results: Some(highest),
        })),
    }
}

#[cfg(test)]
mod tests {
    use crate::row::Provenance;
    use std::num::NonZeroU64;

    use rstest::rstest;

    use super::{
        ADDITIONAL_RESULT, QUERY, ResolvedQueryPrices, ResultTier, SearchQuery, Surcharge, price,
    };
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
            additional_result_default: None,
            configured_cost_per_query: None,
            mode: None,
            resolved: None,
        }
    }

    const UNSORTED_WITH_A_GAP: [ResultTier; 2] = [
        ResultTier {
            max_results_range: [26.0, 100.0],
            input_cost_per_query: 0.025,
        },
        ResultTier {
            max_results_range: [5.0, 20.0],
            input_cost_per_query: 0.005,
        },
    ];

    #[rstest]
    #[case::a_flat_row(&[], 10.0, 0.5, 0.5)]
    #[case::the_first_tier_holding_the_count(&UNSORTED_WITH_A_GAP, 26.0, 0.5, 0.025)]
    #[case::a_later_tier(&UNSORTED_WITH_A_GAP, 5.0, 0.5, 0.005)]
    #[case::a_count_in_a_gap_bills_the_last_listed_tier(&UNSORTED_WITH_A_GAP, 22.5, 0.5, 0.005)]
    #[case::a_count_below_every_tier_bills_the_last_listed_tier(&UNSORTED_WITH_A_GAP, 0.0, 0.5, 0.005)]
    #[case::a_price_below_zero_bills_nothing(&[], 10.0, -0.5, 0.0)]
    #[case::a_price_that_is_not_a_number_bills_nothing(&[], 10.0, f64::NAN, 0.0)]
    fn a_resolved_row_bills_its_own_query_prices(
        #[case] tiers: &[ResultTier],
        #[case] requested_results: f64,
        #[case] cost_per_query: f64,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("exa_ai/search", unit_row(&[(QUERY, 9.0)]));
        let resolved = SearchQuery {
            resolved: Some(ResolvedQueryPrices {
                cost_per_query,
                tiers: tiers.to_vec(),
                requested_results,
                surcharges: Vec::new(),
            }),
            ..query(3, None, 0)
        };
        assert_eq!(total_of(price(&source, &resolved)), 3.0 * expected);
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
    #[case::no_results_is_the_first_tier(Some(0), 0.005)]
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
    fn a_resolved_row_adds_its_surcharges_to_the_queries() {
        let source = TestSource::with_row("exa_ai/search", unit_row(&[(QUERY, 9.0)]));
        let resolved = SearchQuery {
            resolved: Some(ResolvedQueryPrices {
                cost_per_query: 0.5,
                tiers: Vec::new(),
                requested_results: 0.0,
                surcharges: vec![
                    Surcharge {
                        units: 4,
                        cost_per_unit: 0.25,
                    },
                    Surcharge {
                        units: 2,
                        cost_per_unit: 0.125,
                    },
                ],
            }),
            ..query(1, None, 0)
        };
        assert_eq!(total_of(price(&source, &resolved)), 1.75);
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
    #[case::neither_registered(Provenance::Catalog, Provenance::Catalog, 4.0)]
    #[case::only_the_generic_row_registered(Provenance::Registered, Provenance::Catalog, 1.0)]
    #[case::both_registered(Provenance::Registered, Provenance::Registered, 4.0)]
    fn a_runtime_price_on_the_generic_row_holds_until_the_mode_row_is_registered(
        #[case] generic: Provenance,
        #[case] moded: Provenance,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("tavily/search", unit_row(&[(QUERY, 0.5)]))
            .and_row("tavily/search-advanced", unit_row(&[(QUERY, 2.0)]))
            .with_provenance("tavily/search", generic)
            .with_provenance("tavily/search-advanced", moded);
        let advanced = SearchQuery {
            header: header(vec![candidate(
                Provider::Other("tavily".into()),
                "tavily/search",
            )]),
            mode: Some("advanced".into()),
            ..query(2, None, 0)
        };
        assert_eq!(total_of(price(&source, &advanced)), expected);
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
