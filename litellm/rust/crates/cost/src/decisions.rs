//! Decisions calls, Python's `decisions_cost`. A row's `_decisions` prices replace the online prices of the same
//! name, and the call is then priced by the plain token rule with no provider rule on top. A provider that bills a
//! decision per request bills its query price once instead. A row with no `_decisions` price is priced as the
//! token call it otherwise is
//!
//! Python reads the provider off the row. This reads it off the candidate, which names the same provider for a
//! catalog row. A row the caller resolved answers `NotPorted`

use crate::calculate;
use crate::call::CallContext;
use crate::money::Usd;
use crate::price::{Channel, InputUnit, Meter, Price, Prices, When};
use crate::priced::{Line, Outcome, Quantity, Side};
use crate::query::{Kind, PriceSource, Provider, TokensQuery};
use crate::receipt::{PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowSource};
use crate::{metered, tokens};

const QUERY: Meter = Meter::Input(InputUnit::Query { over_results: None });
const REQUEST_PRICED_PROVIDERS: [&str; 1] = ["parallel_ai"];

pub(crate) fn price<S: RowSource>(source: &S, query: &TokensQuery) -> PriceOutcome {
    let header = &query.header;
    // a decisions price ignores the cost a provider reported, and a row with none is priced as the token call
    if header.source != PriceSource::Catalog {
        return Unpriced::NotPorted(Kind::Decisions).into();
    }
    let found = header.candidates.iter().find_map(|candidate| {
        let at = source.resolve(candidate)?;
        Some((candidate, source.row(&at)?, at))
    });
    let Some((candidate, row, at)) = found else {
        return Unpriced::NoRow {
            tried: header.candidates.clone(),
        }
        .into();
    };
    let usage = query.usage.to_billed_usage();
    let listed = row.prices().for_prompt(usage.prompt_tokens);
    let decisions = listed.for_decisions();
    let request = matches!(&candidate.provider, Provider::Other(name) if REQUEST_PRICED_PROVIDERS.contains(&name.as_str()))
        .then(|| request_price(listed, decisions.as_ref()))
        .flatten();
    let (lines, defaulted_to_zero, prompt, completion) = match (request, &decisions) {
        (Some(line), _) => (vec![line.clone()], Vec::new(), line.amount, Usd::ZERO),
        (None, None) => return tokens::price(source, query),
        (None, Some(decisions)) => {
            match calculate(decisions, row.adjustments(), &usage, &call(query)) {
                Outcome::Priced(priced) => (
                    priced.lines,
                    priced.missing,
                    priced.prompt,
                    priced.completion,
                ),
                Outcome::Unpriced { missing } => (Vec::new(), missing, Usd::ZERO, Usd::ZERO),
            }
        }
    };
    metered::settled(
        source,
        header,
        Receipt {
            candidate: Some(candidate.clone()),
            row: Some(at),
            lines,
            defaulted_to_zero,
            prompt,
            completion,
            ..metered::empty(header)
        },
    )
    .into()
}

/// The price of one request. A row that also bills tokens bills the request only when it lists a decisions
/// query price of its own
fn request_price(listed: &Prices, decisions: Option<&Prices>) -> Option<Line> {
    let merged = decisions.unwrap_or(listed);
    let online = |meter: Meter| merged.get(&Price::online(meter, When::default()));
    let unit_price = online(QUERY)?;
    let bills_tokens = [Meter::TEXT_INPUT, Meter::TEXT_OUTPUT]
        .into_iter()
        .any(|meter| online(meter).is_some_and(|rate| rate.get() != 0.0));
    let own = listed
        .get(&Price {
            meter: QUERY,
            channel: Channel::Decisions,
            when: When::default(),
        })
        .is_some();
    (own || !bills_tokens).then(|| Line {
        meter: QUERY,
        quantity: Quantity::Count(1),
        unit_price,
        amount: unit_price * Quantity::Count(1),
        fallback_from: None,
        side: Side::Prompt,
    })
}

/// `generic_cost_per_token` reads the tier and the OpenAI residency and FedRAMP uplifts, and nothing else
fn call(query: &TokensQuery) -> CallContext {
    let basis = &query.header.basis;
    CallContext {
        tier: basis.service_tier,
        channel: Channel::Online,
        residency: basis.residency(),
        fedramp_endpoint: basis.fedramp(),
        non_global_endpoint: false,
        speed: None,
        inference_geo: None,
        completion_window: None,
        at: basis.at,
        overlay: None,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::testing::{
        TestRow, TestSource, channel_over, text_row, tokens_query, total_of, unit_row, usage,
    };

    fn with_request_price(prices: Prices) -> Prices {
        Prices::new(
            prices
                .iter()
                .map(|(price, rate)| (price.clone(), rate))
                .chain([(
                    Price::online(QUERY, When::default()),
                    crate::money::UnitPrice::new(0.5).unwrap(),
                )])
                .collect(),
            None,
            prices.billing(),
        )
    }

    fn priced(provider: &str, row: TestRow) -> f64 {
        let source = TestSource::with_row("m", row);
        let query = tokens_query(Provider::Other(provider.into()), "m", usage(10, 10));
        total_of(price(&source, &query))
    }

    #[rstest]
    #[case::a_decisions_rate_replaces_the_online_one(&[(Meter::TEXT_INPUT, 3.0)], 40.0)]
    #[case::an_unlisted_meter_keeps_its_online_rate(&[(Meter::CACHE_READ, 9.0)], 20.0)]
    #[case::a_free_decisions_output(&[(Meter::TEXT_OUTPUT, 0.0)], 10.0)]
    fn decisions_prices_lie_over_the_online_ones(
        #[case] decisions: &[(Meter, f64)],
        #[case] expected: f64,
    ) {
        let row = TestRow {
            prices: channel_over(text_row(1.0, 1.0).prices, Channel::Decisions, decisions),
            ..TestRow::default()
        };
        assert_eq!(priced("openai", row), expected);
    }

    #[rstest]
    #[case::a_row_billed_only_per_request(unit_row(&[(QUERY, 0.5)]).prices, &[], 0.5)]
    #[case::a_decisions_request_price_beats_token_rates(text_row(1.0, 1.0).prices, &[(QUERY, 0.25)], 0.25)]
    #[case::an_online_request_price_yields_to_token_rates(
        with_request_price(text_row(1.0, 1.0).prices),
        &[(Meter::TEXT_INPUT, 2.0)],
        30.0
    )]
    fn a_request_priced_provider_bills_one_request(
        #[case] online: Prices,
        #[case] decisions: &[(Meter, f64)],
        #[case] expected: f64,
    ) {
        let row = TestRow {
            prices: channel_over(online, Channel::Decisions, decisions),
            ..TestRow::default()
        };
        assert_eq!(priced("parallel_ai", row), expected);
    }

    #[rstest]
    fn another_provider_never_bills_per_request() {
        let row = TestRow {
            prices: channel_over(
                unit_row(&[(QUERY, 0.5)]).prices,
                Channel::Decisions,
                &[(Meter::TEXT_INPUT, 2.0)],
            ),
            ..TestRow::default()
        };
        assert_eq!(priced("openai", row), 20.0);
    }

    #[rstest]
    fn a_row_without_decisions_prices_is_priced_as_a_token_call() {
        let source = TestSource::with_row("m", text_row(1.0, 1.0));
        let query = tokens_query(Provider::Anthropic, "m", usage(10, 10));
        assert_eq!(price(&source, &query), tokens::price(&source, &query));
    }

    #[rstest]
    fn a_missing_row_does_not_price() {
        let query = tokens_query(Provider::Anthropic, "m", usage(1, 1));
        assert!(matches!(
            price(&TestSource::default(), &query),
            PriceOutcome::Unpriced(Unpriced::NoRow { .. })
        ));
    }
}
