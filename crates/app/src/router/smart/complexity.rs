//! The complexity router as a strategy of step 0 (design §8.24.3), for the local heuristic
//! classifier: the newest user text is scored by the v1 scorer of the profile, the tier it maps to
//! picks the tier's target, and a tier with no target the caller may use goes to the profile's
//! fallback tier, then to its default target.
//!
//! A profile whose `classifier_type` is not `heuristic` is not served by this strategy and its
//! router group is unavailable; it is never routed by a classifier it was not configured with.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::complexity::heuristic_v1::{self, HeuristicCfg};
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::{
    ClassifierType, ComplexityCfg, RouterProfileConfig, RouterProfileRow,
};
use litellm_domain::smart_routing::text::last_user_text;
use litellm_domain::smart_routing::tiers::{TierParams, TierTarget};

use super::hook::{SmartCtx, SmartError, SmartStrategy, StrategyDecision};

#[derive(Default)]
pub struct ComplexityStrategy {
    scorers: Mutex<HashMap<(RouterProfileId, u64), Arc<HeuristicCfg>>>,
}

impl ComplexityStrategy {
    pub fn new() -> ComplexityStrategy {
        ComplexityStrategy::default()
    }

    /// The scorer a profile version describes, compiled once.
    fn scorer(
        &self,
        profile: &RouterProfileRow,
        cfg: &ComplexityCfg,
    ) -> Result<Arc<HeuristicCfg>, SmartError> {
        let key = (profile.id, profile.version);
        if let Some(scorer) = self
            .scorers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(scorer));
        }
        let scorer = Arc::new(HeuristicCfg::from_profile(cfg).map_err(|_| SmartError::Config)?);
        let mut scorers = self.scorers.lock().unwrap_or_else(PoisonError::into_inner);
        scorers.retain(|(id, version), _| *id != profile.id || *version == profile.version);
        scorers.insert(key, Arc::clone(&scorer));
        Ok(scorer)
    }
}

/// The first model of the tier's target the caller may use, with the overrides written beside it.
fn pick<'t>(cx: &SmartCtx<'_>, target: &'t TierTarget) -> Option<(&'t str, TierParams)> {
    match target {
        TierTarget::Model(name) => cx
            .available(name)
            .then_some((name.as_str(), TierParams::default())),
        TierTarget::Object { model_name, params } => cx
            .available(model_name)
            .then_some((model_name.as_str(), *params)),
        TierTarget::Pool(entries) => entries.iter().find_map(|entry| pick(cx, entry)),
    }
}

impl SmartStrategy for ComplexityStrategy {
    fn candidate_groups(&self, profile: &RouterProfileRow) -> Vec<String> {
        let tiers = match &profile.config {
            Some(RouterProfileConfig::Complexity(cfg)) => cfg
                .tiers
                .values()
                .flat_map(|target| target.model_names().into_iter().map(str::to_owned))
                .collect(),
            _ => Vec::new(),
        };
        tiers
            .into_iter()
            .chain(profile.default_target.clone())
            .collect()
    }

    fn route<'a>(
        &'a self,
        cx: &'a SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<StrategyDecision, SmartError>> {
        Box::pin(async move {
            let RouterProfileConfig::Complexity(cfg) = cx.config else {
                return Err(SmartError::Config);
            };
            if cfg.classifier_type != ClassifierType::Heuristic {
                return Err(SmartError::Config);
            }
            let default = || -> Result<StrategyDecision, SmartError> {
                let name = cx
                    .profile
                    .default_target
                    .as_deref()
                    .ok_or(SmartError::NoDefaultTarget)?;
                Ok(StrategyDecision::to(name, Cause::DefaultModelFallback))
            };
            let Some(text) = last_user_text(cx.messages, usize::MAX) else {
                return default();
            };
            let scorer = self.scorer(cx.profile, cfg)?;
            let (_, classified) = heuristic_v1::classify(&text, &scorer);
            let cause = if classified.reasoning_override {
                Cause::ReasoningOverride
            } else {
                Cause::HeuristicScorer
            };
            let tier = classified.tier.name();
            let chosen = [Some(tier), cfg.fallback_tier.as_deref()]
                .into_iter()
                .flatten()
                .find_map(|name| {
                    let target = cfg.tiers.get(name)?;
                    pick(cx, target).map(|(model, params)| (name, model, params))
                });
            let Some((used_tier, model, params)) = chosen else {
                return default();
            };
            let mut decision = StrategyDecision::to(model, cause);
            decision.tier = Some(used_tier.to_owned());
            decision.params = params;
            Ok(decision)
        })
    }

    fn tier_params(&self, config: &RouterProfileConfig, tier: &str) -> TierParams {
        match config {
            RouterProfileConfig::Complexity(cfg) => match cfg.tiers.get(tier) {
                Some(TierTarget::Object { params, .. }) => *params,
                _ => TierParams::default(),
            },
            _ => TierParams::default(),
        }
    }
}
