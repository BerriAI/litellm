//! The free quota claim of a settled call (design §6.4 `search_free_requests`, §8.23.9): the
//! units the ledger counts against the credential's quota when it settles the call.

use litellm_domain::cost::free_quota::{FreeQuotaClaim, group_key, period_start};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::price::{Prices, WebSearchUnit};
use litellm_domain::ids::CredentialId;
use litellm_domain::usage::{ServerToolKind, Usage};

/// The claim of a call that used web search, for an entry with a free quota. `None` when the
/// entry has no quota, the call ran on no stored credential of the deployment (a client's own
/// key gets no discount, so one tenant's key never spends another's quota), or it made no web
/// search. A call that searched with several tiers claims the first tier's calls.
pub fn claim_for(
    prices: &Prices,
    usage: &Usage,
    credential: Option<CredentialId>,
    model: &str,
    at: jiff::Timestamp,
) -> Option<FreeQuotaClaim> {
    let free = prices.free_requests()?;
    let credential = credential?;
    let (tier, calls) = usage
        .server_tool_calls
        .iter()
        .find_map(|(kind, calls)| match kind {
            ServerToolKind::WebSearch { tier } if *calls > 0 => Some((*tier, *calls)),
            ServerToolKind::WebSearch { .. } | ServerToolKind::GoogleMaps => None,
        })?;
    let units = match prices.billing().web_search {
        WebSearchUnit::PerQuery => calls,
        WebSearchUnit::PerPrompt => 1,
    };
    let period_start = match period_start(free.period, at) {
        Ok(start) => start,
        Err(error) => {
            tracing::error!(%error, "free_quota_period_start_failed");
            return None;
        }
    };
    Some(FreeQuotaClaim {
        credential,
        group: group_key(free, model),
        period_start,
        allowance: free.count,
        units,
        meter: Meter::WebSearch(tier),
    })
}
