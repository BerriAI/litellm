//! The counterfactual a complexity router's savings are measured against (design §8.24.7): the
//! candidate of the profile's pool that is dearest on the fixed reference request. The pool and the
//! prices are facts of the profile and the price version, not of the caller, so the answer is cached
//! per (profile, profile version, price version) and never derived in a dry run.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use litellm_domain::cost::apply::{PricingContext, apply_peak};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::money::Money;
use litellm_domain::router::policy::CAPTURE_PLACEHOLDER;
use litellm_domain::smart_routing::profile::{ComplexityCfg, ComplexityTier, RouterProfileConfig};
use litellm_domain::smart_routing::savings_baseline::{
    Baseline, BaselineCache, Candidate, PriceCatalogView, REFERENCE_CACHE_READ_TOKENS,
    REFERENCE_CACHE_WRITE_TOKENS, REFERENCE_COMPLETION_TOKENS, REFERENCE_PROMPT_TOKENS, derive,
};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::config::{DeploymentRow, ModelGroupRow, RouterProfileRow};
use litellm_ports::provider::upstream_model_of;

use crate::config::Snapshot;

/// The built-in tiers from the most severe down.
const SEVERITY: [ComplexityTier; 5] = [
    ComplexityTier::Reasoning,
    ComplexityTier::Complex,
    ComplexityTier::Medium,
    ComplexityTier::Simple,
    ComplexityTier::NonReasoning,
];

/// Derives and remembers the savings baselines of the complexity profiles.
#[derive(Default)]
pub struct SavingsBaselines {
    cache: Mutex<BaselineCache>,
}

impl SavingsBaselines {
    /// The baseline of `profile`; `None` for a profile of another kind, a pool that cannot be priced
    /// or a snapshot without an active catalog.
    pub fn of(&self, snapshot: &Snapshot, profile: &RouterProfileRow) -> Option<Baseline> {
        let Some(RouterProfileConfig::Complexity(config)) = &profile.config else {
            return None;
        };
        let version = price_version(snapshot)?;
        let derived = || {
            let pool = Pool::of(snapshot, profile, config);
            derive(&pool.candidates, &pool)
        };
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.get_or_derive(profile.id, profile.version, version, derived)
    }
}

pub(super) fn version_of(snapshot: &Snapshot) -> Option<PriceVersion> {
    Some(PriceVersion {
        catalog: snapshot.global.active_catalog.as_ref()?.id,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    })
}

fn price_version(snapshot: &Snapshot) -> Option<u64> {
    let mut hasher = DefaultHasher::new();
    version_of(snapshot)?.hash(&mut hasher);
    Some(hasher.finish())
}

/// The models the tiers of a profile can run, with the deployments they came from.
struct Pool<'a> {
    snapshot: &'a Snapshot,
    owner: Option<litellm_domain::ids::OrgId>,
    candidates: Vec<Candidate>,
    deployments: Vec<(Candidate, DeploymentRow)>,
    at: jiff::Timestamp,
}

impl<'a> Pool<'a> {
    fn of(snapshot: &'a Snapshot, profile: &RouterProfileRow, config: &ComplexityCfg) -> Pool<'a> {
        let mut pool = Pool {
            snapshot,
            owner: profile.owner_org,
            candidates: Vec::new(),
            deployments: Vec::new(),
            at: jiff::Timestamp::now(),
        };
        for name in pool_groups(config) {
            pool.add_group(&name);
        }
        pool.candidates.sort();
        pool.candidates.dedup();
        pool
    }

    /// A group of the profile's own scope: the organization's, else the gateway's.
    fn group(&self, name: &str) -> Option<&'a ModelGroupRow> {
        let own = self
            .owner
            .and_then(|org| self.snapshot.orgs.get(&org))
            .and_then(|config| config.model_groups.iter().find(|row| row.name == name));
        own.or_else(|| {
            self.snapshot
                .global
                .model_groups
                .iter()
                .find(|row| row.name == name)
        })
    }

    fn deployments_of(&self, group: &ModelGroupRow) -> Vec<&'a DeploymentRow> {
        let own = self
            .owner
            .and_then(|org| self.snapshot.orgs.get(&org))
            .map(|config| config.deployments.as_slice())
            .unwrap_or_default();
        own.iter()
            .chain(self.snapshot.global.deployments.iter())
            .filter(|row| row.model_group_id == group.id && row.enabled)
            .filter(|row| !row.upstream_model.contains(CAPTURE_PLACEHOLDER))
            .collect()
    }

    /// A tier entry that names a group yields its deployments as `provider/model`; one that names
    /// no group is priced under its own name when that name carries a provider.
    fn add_group(&mut self, name: &str) {
        match self.group(name) {
            Some(group) => {
                for row in self.deployments_of(group) {
                    let candidate = Candidate {
                        model: format!("{}/{}", row.provider, upstream_model_of(row, None)),
                        deployment_id: Some(row.id),
                    };
                    self.candidates.push(candidate.clone());
                    self.deployments.push((candidate, row.clone()));
                }
            }
            None if name.contains('/') => self.candidates.push(Candidate {
                model: name.to_owned(),
                deployment_id: None,
            }),
            None => {}
        }
    }

    fn usage(fold_cache: bool) -> Usage {
        let (read, write) = if fold_cache {
            (0, 0)
        } else {
            (REFERENCE_CACHE_READ_TOKENS, REFERENCE_CACHE_WRITE_TOKENS)
        };
        Usage {
            input_uncached: REFERENCE_PROMPT_TOKENS - read - write,
            cache_read: read,
            cache_write_5m: write,
            output_text: REFERENCE_COMPLETION_TOKENS,
            usage_source: UsageSource::Estimated,
            ..Usage::default()
        }
    }
}

impl PriceCatalogView for Pool<'_> {
    fn reference_cost(&self, candidate: &Candidate) -> Option<Money> {
        let entry = match candidate.deployment_id {
            Some(id) => {
                let (_, row) = self
                    .deployments
                    .iter()
                    .find(|(c, _)| c.deployment_id == Some(id))?;
                self.snapshot
                    .priced_entry(row, &upstream_model_of(row, None), self.at)?
            }
            None => self
                .snapshot
                .entry_for(self.owner, "", &candidate.model, None)?,
        };
        let ctx = PricingContext {
            at: self.at,
            explicit_cache: false,
            price_version: version_of(self.snapshot)?,
        };
        let price = |usage: &Usage| {
            apply_peak(
                &entry.lowered.prices,
                &entry.lowered.adjustments,
                usage,
                &ctx,
            )
            .ok()
        };
        let mut cost = price(&Pool::usage(false))?;
        if cost
            .price_missing
            .iter()
            .any(|meter| matches!(meter, Meter::CacheRead { .. } | Meter::CacheWrite { .. }))
        {
            cost = price(&Pool::usage(true))?;
        }
        cost.price_missing.is_empty().then_some(cost.total)
    }
}

/// The group names a profile's baseline pool draws on: the most severe configured built-in tier,
/// or every tier when the profile defines its own tiers (they have no severity order).
fn pool_groups(config: &ComplexityCfg) -> Vec<String> {
    let names = |target: &litellm_domain::smart_routing::tiers::TierTarget| {
        target
            .model_names()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    if config.tier_definitions.is_some() {
        return config.tiers.values().flat_map(names).collect();
    }
    SEVERITY
        .iter()
        .find_map(|tier| config.tiers.get(tier.name()))
        .map(names)
        .unwrap_or_default()
}

/// Input tokens the unit price of a group is taken over; the price per token is its cost divided
/// by this, so the figure keeps the precision of the catalog's per-token prices.
const PRICE_VIEW_INPUT_TOKENS: u64 = 1_000_000;

/// What one input token of the models of a group costs, as the catalog prices it: the dearest of
/// the group's deployments, because the router may land on any of them. `None` when the group has
/// no deployment, a deployment is a wildcard, or any deployment cannot be priced: an unpriced
/// group is never priced at zero, and a ranking gives it no cost advantage.
///
/// This is the one price view of the smart routers; the savings baseline prices its candidates
/// through the same `apply_peak` call.
pub fn input_cost_per_token(snapshot: &Snapshot, rows: &[DeploymentRow]) -> Option<f64> {
    use rust_decimal::prelude::ToPrimitive;
    if rows.is_empty() {
        return None;
    }
    let at = jiff::Timestamp::now();
    let ctx = PricingContext {
        at,
        explicit_cache: false,
        price_version: version_of(snapshot)?,
    };
    let usage = Usage {
        input_uncached: PRICE_VIEW_INPUT_TOKENS,
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    };
    let mut dearest: Option<Money> = None;
    for row in rows {
        if row.upstream_model.contains(CAPTURE_PLACEHOLDER) {
            return None;
        }
        let entry = snapshot.priced_entry(row, &upstream_model_of(row, None), at)?;
        let cost = apply_peak(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
        .ok()?;
        if !cost.price_missing.is_empty() {
            return None;
        }
        dearest = Some(match dearest {
            Some(best) if best.amount() >= cost.total.amount() => best,
            _ => cost.total,
        });
    }
    dearest?
        .amount()
        .to_f64()
        .map(|total| total / PRICE_VIEW_INPUT_TOKENS as f64)
}
