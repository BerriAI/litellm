//! MCP tool prices (design §8.10.16): exact tool, then `*`, then the explicit 0.0 a tool without
//! a price row is billed at.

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

/// The per-call price: the exact tool's row, else the server's `*` row, else an explicit 0.0. A
/// tool call is never unpriced: the design states 0.0 as the price of a tool with no row (Python's
/// `default_cost_per_query` defaults to 0), so a free call is priced, not missing a price (user
/// ruling 2026-12-06). A zero price creates no billing operation unless a hard budget applies.
pub fn price_for(prices: &[ToolPrice], server: McpServerId, tool: &str) -> Money {
    let of_server = || prices.iter().filter(|p| p.server == server);
    let exact = of_server().find(|p| matches!(&p.tool, PriceKey::Exact(name) if name == tool));
    let matched = exact.or_else(|| of_server().find(|p| p.tool == PriceKey::Star));
    matched.map_or(Money::ZERO, |p| p.unit)
}
