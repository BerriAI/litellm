//! Step ⑥ of candidate selection (§8.3): the routing strategies. Randomness enters only as
//! the caller-supplied `draw` (D43); ties are broken by it unless the strategy says otherwise.
//!
//! The usage-based pair follows `litellm/router_strategy/lowest_tpm_rpm{,_v2}.py`: both skip a
//! deployment that cannot take one more request of the estimated size; v1 then takes the first
//! deployment with the most remaining tpm, v2 draws among the tied ones.

use std::cmp::Reverse;

use serde::{Deserialize, Serialize};

use crate::ids::DeploymentId;

use super::select::CandidateFacts;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    #[default]
    WeightedRandom,
    LeastBusy,
    LowestLatency,
    UsageBased,
    UsageBasedV2,
    LowestCost,
    Lar1,
}

persisted_names!(Strategy, name, {
    WeightedRandom => "weighted_random",
    LeastBusy => "least_busy",
    LowestLatency => "lowest_latency",
    UsageBased => "usage_based",
    UsageBasedV2 => "usage_based_v2",
    LowestCost => "lowest_cost",
    Lar1 => "lar1",
});

impl Strategy {
    /// Whether the strategy may pick `c` at all; only the usage-based strategies exclude.
    pub(crate) fn admits(self, c: &CandidateFacts, estimated_tokens: u64) -> bool {
        match self {
            Strategy::UsageBased | Strategy::UsageBasedV2 => {
                c.remaining_rpm.is_none_or(|rpm| rpm > 0)
                    && c.remaining_tpm.is_none_or(|tpm| tpm >= estimated_tokens)
            }
            Strategy::WeightedRandom
            | Strategy::LeastBusy
            | Strategy::LowestLatency
            | Strategy::LowestCost
            | Strategy::Lar1 => true,
        }
    }

    /// Pick from a pool every member of which [`Strategy::admits`]; `None` only for an empty pool.
    /// An unknown latency counts as 0 so new deployments get explored; an unknown cost ranks last.
    pub(crate) fn pick(
        self,
        pool: &[&CandidateFacts],
        draw: u64,
        lar1_target: Option<&str>,
    ) -> Option<DeploymentId> {
        let remaining_tpm = |c: &CandidateFacts| Reverse(c.remaining_tpm.unwrap_or(u64::MAX));
        match self {
            Strategy::WeightedRandom => weighted(pool, draw),
            Strategy::LeastBusy => among_min(pool, draw, |c| c.in_flight),
            Strategy::LowestLatency => among_min(pool, draw, |c| c.ewma_latency_ms.unwrap_or(0)),
            Strategy::UsageBased => pool
                .iter()
                .min_by_key(|c| remaining_tpm(c))
                .map(|c| c.deployment),
            Strategy::UsageBasedV2 => among_min(pool, draw, remaining_tpm),
            Strategy::LowestCost => among_min(pool, draw, |c| {
                (c.unit_cost.is_none(), c.unit_cost, Reverse(c.weight))
            }),
            Strategy::Lar1 => pool
                .iter()
                .find(|c| lar1_target.is_some() && c.lar1_type.as_deref() == lar1_target)
                .or_else(|| pool.first())
                .map(|c| c.deployment),
        }
    }
}

/// `draw mod total weight` lands in one deployment's weight interval; all-zero weights draw uniformly.
fn weighted(pool: &[&CandidateFacts], draw: u64) -> Option<DeploymentId> {
    let total = pool
        .iter()
        .fold(0u64, |acc, c| acc.saturating_add(u64::from(c.weight)));
    let Some(point) = draw.checked_rem(total) else {
        return nth_by_draw(pool, draw);
    };
    pool.iter()
        .scan(0u64, |end, c| {
            *end = end.saturating_add(u64::from(c.weight));
            Some((*end, c.deployment))
        })
        .find(|(end, _)| point < *end)
        .map(|(_, deployment)| deployment)
}

fn among_min<K: Ord>(
    pool: &[&CandidateFacts],
    draw: u64,
    key: impl Fn(&CandidateFacts) -> K,
) -> Option<DeploymentId> {
    let best = pool.iter().map(|c| key(c)).min()?;
    let tied: Vec<&CandidateFacts> = pool.iter().copied().filter(|c| key(c) == best).collect();
    nth_by_draw(&tied, draw)
}

fn nth_by_draw(pool: &[&CandidateFacts], draw: u64) -> Option<DeploymentId> {
    let len = u64::try_from(pool.len()).ok()?;
    let index = usize::try_from(draw.checked_rem(len)?).ok()?;
    pool.get(index).map(|c| c.deployment)
}
