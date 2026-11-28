//! Cost of one agent call (§8.23.7, `A2ACostCalculator`).

use rust_decimal::Decimal;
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

/// A custom `response_cost` wins, then `cost_per_query`, then token prices times the estimate when
/// either token price is set, then zero. A negative custom cost is not a credit and counts as zero.
pub fn cost(
    price: &AgentPrice,
    custom: Option<Decimal>,
    estimate: &Estimate,
) -> Result<Money, MoneyError> {
    if let Some(custom) = custom {
        return Ok(Money::new(custom.max(Decimal::ZERO)));
    }
    if let Some(per_query) = price.cost_per_query {
        return Ok(Money::new(per_query.per_unit()));
    }
    if price.input_cost_per_token.is_none() && price.output_cost_per_token.is_none() {
        return Ok(Money::ZERO);
    }
    side(price.input_cost_per_token, estimate.input_tokens)?
        .checked_add(side(price.output_cost_per_token, estimate.output_tokens)?)
}

const CHARS_PER_TOKEN: u64 = 4;

/// The tokens a text is estimated to hold, four characters to a token and at least one for a
/// text that is not empty.
pub fn estimate_tokens(text: &str) -> u64 {
    let chars = u64::try_from(text.chars().count()).unwrap_or(u64::MAX);
    chars.div_ceil(CHARS_PER_TOKEN)
}

impl AgentPrice {
    /// Whether a call is charged by the token and no flat price overrides it.
    pub fn is_token_priced(&self) -> bool {
        self.cost_per_query.is_none()
            && (self.input_cost_per_token.is_some() || self.output_cost_per_token.is_some())
    }
}

fn side(unit: Option<UnitPrice>, tokens: u64) -> Result<Money, MoneyError> {
    match unit {
        Some(unit) => unit.times(Quantity::from_u64(tokens)),
        None => Ok(Money::ZERO),
    }
}

/// The most a call can cost: the flat price, or the token prices times the request's input and
/// the output cap. `None` when the call is charged by output tokens and no cap bounds them, so a
/// hard budget cannot hold a reservation for it.
pub fn upper_bound(
    price: &AgentPrice,
    input_tokens: u64,
    max_output_tokens: Option<u64>,
) -> Result<Option<Money>, MoneyError> {
    if let Some(per_query) = price.cost_per_query {
        return Ok(Some(Money::new(per_query.per_unit())));
    }
    if !price.is_token_priced() {
        return Ok(Some(Money::ZERO));
    }
    let output = match (price.output_cost_per_token, max_output_tokens) {
        (None, _) => Money::ZERO,
        (Some(unit), Some(cap)) => unit.times(Quantity::from_u64(cap))?,
        (Some(_), None) => return Ok(None),
    };
    side(price.input_cost_per_token, input_tokens)?
        .checked_add(output)
        .map(Some)
}
