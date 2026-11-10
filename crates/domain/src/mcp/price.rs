//! MCP tool prices (design §8.10.16): exact tool, then `*`, then no price.

use crate::ids::McpServerId;
use crate::money::Money;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PriceKey {
    Exact(String),
    Star,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPrice {
    pub server: McpServerId,
    pub tool: PriceKey,
    pub unit: Money,
}

/// The per-call price, or `None` when the tool is unpriced. A zero price is "no price": no
/// billing operation is created for it.
pub fn price_for(prices: &[ToolPrice], server: McpServerId, tool: &str) -> Option<Money> {
    let of_server = || prices.iter().filter(|p| p.server == server);
    let exact = of_server().find(|p| matches!(&p.tool, PriceKey::Exact(name) if name == tool));
    let matched = exact.or_else(|| of_server().find(|p| p.tool == PriceKey::Star));
    matched
        .map(|p| p.unit)
        .filter(|unit| !unit.amount().is_zero())
}
