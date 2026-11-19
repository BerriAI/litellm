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
    let side = |unit: Option<UnitPrice>, tokens: u64| match unit {
        Some(unit) => unit.times(Quantity::from_u64(tokens)),
        None => Ok(Money::ZERO),
    };
    side(price.input_cost_per_token, estimate.input_tokens)?
        .checked_add(side(price.output_cost_per_token, estimate.output_tokens)?)
}
