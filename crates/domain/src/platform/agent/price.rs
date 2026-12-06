//! Cost of one agent call (§8.23.7, `A2ACostCalculator`).

use serde::{Deserialize, Serialize};

use crate::money::{Money, MoneyError, Quantity, UnitPrice};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentPrice {
    #[serde(default)]
    pub cost_per_query: Option<UnitPrice>,
    #[serde(default)]
    pub input_cost_per_token: Option<UnitPrice>,
    #[serde(default)]
    pub output_cost_per_token: Option<UnitPrice>,
}

/// Token usage estimated from the request and response text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// The rate an agent call is billed at: a flat price per call, or a price for each token side.
/// Only [`rate`] builds one, so a rate always prices every unit the call is metered by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentRate {
    PerQuery(UnitPrice),
    Tokens { input: UnitPrice, output: UnitPrice },
}

/// Why an agent price leaves a unit the call is metered by without a rate (ruling 71). A free
/// agent states `cost_per_query` 0; a missing price is never read as a free one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PriceGap {
    #[error("`price` is required; state `cost_per_query` 0 for a free agent")]
    Missing,
    #[error(
        "a token price states both `input_cost_per_token` and `output_cost_per_token`; state 0 for a free side"
    )]
    TokenSide,
}

/// The rate of a price: `cost_per_query` when stated (it outranks token prices), else both token
/// prices. No price, a price with no rate, or a token price with one side missing is a gap.
pub fn rate(price: Option<&AgentPrice>) -> Result<AgentRate, PriceGap> {
    let price = price.ok_or(PriceGap::Missing)?;
    if let Some(per_query) = price.cost_per_query {
        return Ok(AgentRate::PerQuery(per_query));
    }
    match (price.input_cost_per_token, price.output_cost_per_token) {
        (Some(input), Some(output)) => Ok(AgentRate::Tokens { input, output }),
        (None, None) => Err(PriceGap::Missing),
        (Some(_), None) | (None, Some(_)) => Err(PriceGap::TokenSide),
    }
}

/// The cost of a call: the flat price, or each token price times its side of the estimate.
pub fn cost(rate: &AgentRate, estimate: &Estimate) -> Result<Money, MoneyError> {
    match *rate {
        AgentRate::PerQuery(per_query) => Ok(Money::new(per_query.per_unit())),
        AgentRate::Tokens { input, output } => input
            .times(Quantity::from_u64(estimate.input_tokens))?
            .checked_add(output.times(Quantity::from_u64(estimate.output_tokens))?),
    }
}

const CHARS_PER_TOKEN: u64 = 4;

/// The tokens a text is estimated to hold, four characters to a token and at least one for a
/// text that is not empty.
pub fn estimate_tokens(text: &str) -> u64 {
    let chars = u64::try_from(text.chars().count()).unwrap_or(u64::MAX);
    chars.div_ceil(CHARS_PER_TOKEN)
}

/// The most a call can cost: the flat price, or the token prices times the request's input and
/// the output cap. `None` when the call is charged by output tokens and no cap bounds them, so a
/// hard budget cannot hold a reservation for it.
pub fn upper_bound(
    rate: &AgentRate,
    input_tokens: u64,
    max_output_tokens: Option<u64>,
) -> Result<Option<Money>, MoneyError> {
    match (*rate, max_output_tokens) {
        (AgentRate::PerQuery(per_query), _) => Ok(Some(Money::new(per_query.per_unit()))),
        (AgentRate::Tokens { .. }, None) => Ok(None),
        (AgentRate::Tokens { input, output }, Some(cap)) => input
            .times(Quantity::from_u64(input_tokens))?
            .checked_add(output.times(Quantity::from_u64(cap))?)
            .map(Some),
    }
}
