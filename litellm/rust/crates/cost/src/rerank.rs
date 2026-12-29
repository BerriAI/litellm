//! The `rerank` kind, a port of the rule every rerank provider shares (`calculate_rerank_cost`,
//! `llms/base_llm/rerank/transformation.py`), which `rerank_cost` (`litellm/cost/rerank/calculator.py`) calls.
//! Search units bill at the query rate, and a row without one bills the input tokens. A response that reports no
//! billed units is free. Jina AI, Voyage, and DashScope bill the total tokens instead, DeepInfra and hosted vLLM
//! pick between the two, and Fireworks AI bills its search units at the query rate or else the token rate. The
//! Fireworks AI catalog lookup behind a row with no query rate stays in Python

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
    #[cfg_attr(feature = "serde", serde(default))]
    pub total_tokens: Option<u64>,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &RerankQuery) -> PriceOutcome {
    let provider = query
        .header
        .candidates
        .first()
        .map(|candidate| candidate.provider.to_string());
    metered::price(source, &query.header, Kind::Rerank, |_, quote| {
        let Some(units) = query.billed_units else {
            return Billed::Charges(Vec::new());
        };
        let priced = |meter: &Meter| quote.rate(meter).is_some();
        let shared = || match (units.search_units, units.input_tokens) {
            (Some(searches), _) if priced(&QUERY) => {
                Some(Charge::prompt(QUERY, Quantity::Count(searches)))
            }
            (_, Some(tokens)) if priced(&Meter::TEXT_INPUT) => {
                Some(Charge::prompt(Meter::TEXT_INPUT, Quantity::Count(tokens)))
            }
            _ => None,
        };
        let total_tokens = || {
            let tokens = units.total_tokens.filter(|_| priced(&Meter::TEXT_INPUT))?;
            Some(Charge::prompt(Meter::TEXT_INPUT, Quantity::Count(tokens)))
        };
        if provider.as_deref() == Some("fireworks_ai") && !priced(&QUERY) {
            return Billed::NotPorted;
        }
        let charge = match provider.as_deref() {
            // Scaleway's config subclasses Jina AI's, and the two Qwen platforms subclass DashScope's
            Some(
                "jina_ai" | "voyage" | "dashscope" | "scaleway" | "qwencloud" | "qwen_ai_platform",
            ) => total_tokens(),
            Some("deepinfra") if priced(&QUERY) && units.search_units.is_some() => shared(),
            Some("deepinfra") => total_tokens(),
            Some("hosted_vllm") => total_tokens()
                .filter(|charge| {
                    charge.quantity != Quantity::Count(0)
                        && quote
                            .rate(&Meter::TEXT_INPUT)
                            .is_some_and(|rate| rate.unit_price * Quantity::Count(1) > Usd::ZERO)
                })
                .or_else(shared),
            Some("fireworks_ai") => units.search_units.map(|searches| {
                Charge::prompt(QUERY, Quantity::Count(searches)).or_rate_of(Meter::TEXT_INPUT)
            }),
            _ => shared(),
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
    use crate::receipt::PriceOutcome;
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
                total_tokens: None,
            }),
        };
        assert_eq!(total_of(price(&source, &query)), expected);
    }

    #[rstest]
    #[case::scaleway_bills_total_tokens("scaleway", &[(Meter::TEXT_INPUT, 0.5)], Some(0.5 * 24.0))]
    #[case::qwencloud_bills_total_tokens("qwencloud", &[(Meter::TEXT_INPUT, 0.5)], Some(0.5 * 24.0))]
    #[case::fireworks_without_a_query_rate_is_left_to_the_host("fireworks_ai", &[(Meter::TEXT_INPUT, 0.5)], None)]
    #[case::fireworks_bills_search_units_at_the_query_rate("fireworks_ai", &[(QUERY, 0.002)], Some(0.002 * 3.0))]
    fn bills_by_the_rule_of_the_providers_config(
        #[case] provider: &str,
        #[case] rates: &[(Meter, f64)],
        #[case] expected: Option<f64>,
    ) {
        let source = TestSource::with_row("some/reranker", unit_row(rates));
        let query = RerankQuery {
            header: header(vec![candidate(
                Provider::Other(provider.into()),
                "some/reranker",
            )]),
            billed_units: Some(RerankBilledUnits {
                search_units: Some(3),
                input_tokens: None,
                total_tokens: Some(24),
            }),
        };
        let priced = match price(&source, &query) {
            outcome @ PriceOutcome::Priced(_) => Some(total_of(outcome)),
            PriceOutcome::Unpriced(_) => None,
        };
        assert_eq!(priced, expected);
    }
}
