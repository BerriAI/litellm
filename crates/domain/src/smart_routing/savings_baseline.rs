//! The counterfactual a complexity router's savings are measured against (§8.24.7): the model the
//! traffic would have run on without a router, which is the priciest candidate of the hardest
//! tier. Candidates are ranked once against a fixed reference request, not per request.

use std::collections::BTreeMap;

use crate::ids::{DeploymentId, RouterProfileId};
use crate::money::Money;

/// The fixed reference request: prompt tokens, of which cache read and cache write, and
/// completion tokens.
pub const REFERENCE_PROMPT_TOKENS: u64 = 20_000;
pub const REFERENCE_CACHE_READ_TOKENS: u64 = 19_000;
pub const REFERENCE_CACHE_WRITE_TOKENS: u64 = 1_000;
pub const REFERENCE_COMPLETION_TOKENS: u64 = 1_000;

/// A model a tier of the pool can run, provider-qualified, with the deployment it came from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Candidate {
    pub model: String,
    pub deployment_id: Option<DeploymentId>,
}

pub type Baseline = Candidate;

/// What the price catalogue says about a candidate.
pub trait PriceCatalogView {
    /// The cost of the reference request on `candidate`; `None` when it cannot be priced.
    fn reference_cost(&self, candidate: &Candidate) -> Option<Money>;
}

/// The candidate that is dearest on the reference request. A candidate that cannot be priced or
/// prices to zero or less is left out; equal prices fall to the greatest of (price, model,
/// deployment id with none smallest), so the answer does not depend on the order of the pool.
/// `None` for an empty or fully unpriced pool, never an error.
pub fn derive(pool: &[Candidate], prices: &impl PriceCatalogView) -> Option<Baseline> {
    pool.iter()
        .filter_map(|candidate| {
            let cost = prices.reference_cost(candidate)?;
            (cost > Money::ZERO).then_some((cost, candidate))
        })
        .max_by(|(cost_a, a), (cost_b, b)| cost_a.cmp(cost_b).then_with(|| a.cmp(b)))
        .map(|(_, candidate)| candidate.clone())
}

/// Baselines per (profile, profile version, price catalogue version); a change of either version
/// derives again.
#[derive(Debug, Default)]
pub struct BaselineCache {
    entries: BTreeMap<(RouterProfileId, u64, u64), Option<Baseline>>,
}

impl BaselineCache {
    pub fn get_or_derive(
        &mut self,
        profile: RouterProfileId,
        profile_version: u64,
        price_version: u64,
        derive: impl FnOnce() -> Option<Baseline>,
    ) -> Option<Baseline> {
        self.entries
            .entry((profile, profile_version, price_version))
            .or_insert_with(derive)
            .clone()
    }
}
