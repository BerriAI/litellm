//! The complexity router as a strategy of step 0 (design §8.24.3), for the local heuristic
//! classifier: the newest user text is scored by the v1 scorer of the profile, the tier it maps to
//! picks the tier's target, and a tier with no target the caller may use goes to the profile's
//! fallback tier, then to its default target.
//!
//! The model classifiers (llm, capability, llm_v2, heuristic_first, hybrid) run only when the strategy
//! was given [`Classifiers`]; without them, and for `oss_classifier` (no contract in the design), a
//! profile is unavailable and is never routed by a classifier it was not configured with.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::complexity::heuristic_v1::HeuristicCfg;
use litellm_domain::smart_routing::complexity::post::{
    conversation_of, human_asks_newest_first, reminder_markers,
};
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::{
    ComplexityCfg, RouterProfileConfig, RouterProfileRow,
};
use litellm_domain::smart_routing::tiers::{TierParams, TierTarget};

use self::classification::{Conversation, classify};
use self::classifier::Classifiers;
use super::hook::{SmartCtx, SmartError, SmartStrategy, StrategyDecision};

pub mod classification;
pub mod classifier;

#[derive(Default)]
pub struct ComplexityStrategy {
    classifiers: Option<Classifiers>,
    scorers: Mutex<HashMap<(RouterProfileId, u64), Arc<HeuristicCfg>>>,
}

impl ComplexityStrategy {
    pub fn new() -> ComplexityStrategy {
        ComplexityStrategy::default()
    }

    /// Serves the model classifiers through `classifiers`.
    pub fn with_classifiers(mut self, classifiers: Classifiers) -> ComplexityStrategy {
        self.classifiers = Some(classifiers);
        self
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
            let default = || -> Result<StrategyDecision, SmartError> {
                let name = cx
                    .profile
                    .default_target
                    .as_deref()
                    .ok_or(SmartError::NoDefaultTarget)?;
                Ok(StrategyDecision::to(name, Cause::DefaultModelFallback))
            };
            let messages = conversation_of(cx.body);
            let Some(text) = human_asks_newest_first(&messages, &reminder_markers(cfg))
                .into_iter()
                .next()
            else {
                return default();
            };
            let scorer = self.scorer(cx.profile, cfg)?;
            let conversation = Conversation {
                text: &text,
                messages: &messages,
            };
            let classified =
                classify(cx, cfg, self.classifiers.as_ref(), &scorer, &conversation).await?;
            let cause = classified.cause;
            let Some(tier) = classified.tier.as_deref() else {
                let mut decision = default()?;
                decision.classifier_model = classified.classifier_model;
                return Ok(decision);
            };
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
            decision.classifier_model = classified.classifier_model;
            decision.classifier_cost = classified.classifier_cost;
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
