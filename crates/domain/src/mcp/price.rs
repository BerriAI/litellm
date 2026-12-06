//! MCP tool prices (design §8.10.16): exact tool, then the server's `*` row. A tool call that
//! matches neither has no price and is refused at admission (user ruling 2026-12-06, rulings 71
//! and 108).

use crate::cost::bound::{PRICE_MISSING, Unboundable};
use crate::ids::McpServerId;
use crate::money::Money;

/// The tool name of a server's default price row: every tool without its own row is priced by it.
pub const DEFAULT_PRICE_TOOL: &str = "*";

/// The refusal of a tool call whose server states no price for the tool and no default price.
pub const TOOL_PRICE_MISSING: Unboundable = Unboundable {
    unit: "mcp_tool_call",
    reason: PRICE_MISSING,
};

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

/// The per-call price: the exact tool's row, else the server's `*` row. A server states its
/// default price when it is registered (an explicit 0.0 for a free server, user ruling 2026-12-06,
/// ruling 108); a call that matches no row is never billed at an implicit 0.0 but refused with
/// [`TOOL_PRICE_MISSING`] (ruling 71). A zero price creates no billing operation unless a hard
/// budget applies.
pub fn price_for(
    prices: &[ToolPrice],
    server: McpServerId,
    tool: &str,
) -> Result<Money, Unboundable> {
    let of_server = || prices.iter().filter(|p| p.server == server);
    let exact = of_server().find(|p| matches!(&p.tool, PriceKey::Exact(name) if name == tool));
    let matched = exact.or_else(|| of_server().find(|p| p.tool == PriceKey::Star));
    matched.map(|p| p.unit).ok_or(TOOL_PRICE_MISSING)
}
