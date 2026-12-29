//! The `a2a` and `mcp` kinds, ports of `A2ACostCalculator` (`litellm/cost/tools/a2a.py`) and
//! `MCPCostCalculator` (`litellm/cost/tools/mcp.py`). Neither reads a catalog row: the platform owner sets the
//! price on the agent or the MCP server. A cost stated for the call wins, then a flat price per query, then for A2A
//! the per-token rates over the reported tokens. A call with no price configured is free

use std::collections::BTreeMap;

use crate::metered;
use crate::money::{UnitPrice, Usd};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::{PriceOutcome, Unpriced};
use crate::row::RowSource;

/// One A2A `send_message` call with the cost parameters of its agent
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct A2aQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// `litellm_params.cost_per_query`
    #[cfg_attr(feature = "serde", serde(default))]
    pub cost_per_query: Option<UnitPrice>,
    /// `litellm_params.input_cost_per_token`
    #[cfg_attr(feature = "serde", serde(default))]
    pub input_cost_per_token: Option<UnitPrice>,
    /// `litellm_params.output_cost_per_token`
    #[cfg_attr(feature = "serde", serde(default))]
    pub output_cost_per_token: Option<UnitPrice>,
    /// Prompt and completion tokens of the call's usage, `None` when it has no usage
    #[cfg_attr(feature = "serde", serde(default))]
    pub tokens: Option<A2aTokens>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct A2aTokens {
    #[cfg_attr(feature = "serde", serde(default))]
    pub prompt: u64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub completion: u64,
}

/// One MCP tool call with the cost info of its server
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct McpQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// The tool that was called
    pub tool_name: Box<str>,
    /// `mcp_server_cost_info.tool_name_to_cost_per_query`
    #[cfg_attr(feature = "serde", serde(default))]
    pub tool_cost_per_query: BTreeMap<Box<str>, UnitPrice>,
    /// `mcp_server_cost_info.default_cost_per_query`
    #[cfg_attr(feature = "serde", serde(default))]
    pub default_cost_per_query: Option<UnitPrice>,
}

pub(crate) fn price_a2a<S: RowSource>(source: &S, query: &A2aQuery) -> PriceOutcome {
    let once = Quantity::Count(1);
    let amount = match (query.cost_per_query, query.tokens) {
        (Some(per_query), _) => per_query * once,
        (None, Some(tokens)) => {
            let side = |rate: Option<UnitPrice>, used: u64| {
                rate.map_or(Usd::ZERO, |rate| rate * Quantity::Count(used))
            };
            side(query.input_cost_per_token, tokens.prompt)
                + side(query.output_cost_per_token, tokens.completion)
        }
        (None, None) => Usd::ZERO,
    };
    stated(source, &query.header, Kind::A2a, amount)
}

pub(crate) fn price_mcp<S: RowSource>(source: &S, query: &McpQuery) -> PriceOutcome {
    let per_query = query
        .tool_cost_per_query
        .get(&query.tool_name)
        .copied()
        .or(query.default_cost_per_query);
    let amount = per_query.map_or(Usd::ZERO, |rate| rate * Quantity::Count(1));
    stated(source, &query.header, Kind::Mcp, amount)
}

/// The reported cost when the call states one, else `configured`
fn stated<S: RowSource>(source: &S, header: &Header, kind: Kind, configured: Usd) -> PriceOutcome {
    let amount = match &header.reported {
        Some(reported) => match Usd::new(reported.usd) {
            Some(amount) => amount,
            None => return Unpriced::NotPorted(kind).into(),
        },
        None => configured,
    };
    metered::stated(source, header, amount)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{A2aQuery, A2aTokens, McpQuery, price_a2a, price_mcp};
    use crate::money::UnitPrice;
    use crate::query::{Header, ReportedCost};
    use crate::testing::{TestSource, header, total_of};

    fn reported(usd: Option<f64>) -> Header {
        Header {
            reported: usd.map(|usd| ReportedCost {
                source: "response_cost".into(),
                usd,
            }),
            ..header(Vec::new())
        }
    }

    #[rstest]
    #[case::nothing_configured(None, None, None, None, Some((100, 50)), 0.0)]
    #[case::flat_price_per_query(None, Some(0.5), Some(0.25), Some(0.25), Some((100, 50)), 0.5)]
    #[case::stated_cost_wins(Some(2.0), Some(0.5), None, None, None, 2.0)]
    #[case::a_stated_zero_wins(Some(0.0), Some(0.5), None, None, None, 0.0)]
    #[case::tokens_both_sides(None, None, Some(0.25), Some(0.5), Some((4, 2)), 2.0)]
    #[case::missing_output_rate_is_free(None, None, Some(0.25), None, Some((4, 2)), 1.0)]
    #[case::token_rates_without_usage(None, None, Some(0.25), Some(0.5), None, 0.0)]
    fn a2a_reads_its_agent_cost_parameters(
        #[case] stated: Option<f64>,
        #[case] per_query: Option<f64>,
        #[case] input: Option<f64>,
        #[case] output: Option<f64>,
        #[case] tokens: Option<(u64, u64)>,
        #[case] expected: f64,
    ) {
        let query = A2aQuery {
            header: reported(stated),
            cost_per_query: per_query.and_then(UnitPrice::new),
            input_cost_per_token: input.and_then(UnitPrice::new),
            output_cost_per_token: output.and_then(UnitPrice::new),
            tokens: tokens.map(|(prompt, completion)| A2aTokens { prompt, completion }),
        };
        assert_eq!(
            total_of(price_a2a(&TestSource::default(), &query)),
            expected
        );
    }

    #[rstest]
    #[case::the_tool_has_its_own_price(None, "search", Some(0.25), 0.5)]
    #[case::another_tool_bills_the_default(None, "fetch", Some(0.25), 0.25)]
    #[case::no_default_is_free(None, "fetch", None, 0.0)]
    #[case::a_hook_stated_cost_wins(Some(3.0), "search", Some(0.25), 3.0)]
    fn mcp_reads_its_server_cost_info(
        #[case] stated: Option<f64>,
        #[case] tool: &str,
        #[case] default: Option<f64>,
        #[case] expected: f64,
    ) {
        let query = McpQuery {
            header: reported(stated),
            tool_name: tool.into(),
            tool_cost_per_query: UnitPrice::new(0.5)
                .map(|rate| ("search".into(), rate))
                .into_iter()
                .collect(),
            default_cost_per_query: default.and_then(UnitPrice::new),
        };
        assert_eq!(
            total_of(price_mcp(&TestSource::default(), &query)),
            expected
        );
    }
}
