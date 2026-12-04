//! The quality router as a strategy of step 0 (design §8.24.5): the models are the profile's
//! `available_models` the caller may use, each with the tier, keywords and order its group declares
//! in `routing_preferences`. The decision is the domain's pure `quality::decide`; the router
//! answers with label-only response headers.

use futures_util::future::BoxFuture;
use litellm_domain::smart_routing::adaptive::bandit::DEFAULT_QUALITY_TIER;
use litellm_domain::smart_routing::complexity::heuristic_v1::HeuristicCfg;
use litellm_domain::smart_routing::profile::RouterProfileConfig;
use litellm_domain::smart_routing::quality::{QualityError, QualityModel, decide};
use litellm_domain::smart_routing::text::last_user_text;
use litellm_ports::config::RouterProfileRow;

use super::hook::{SmartCtx, SmartError, SmartStrategy, StrategyDecision};
use crate::router::{group_deployments, group_row};

pub const MODEL_HEADER: &str = "x-litellm-quality-router-model";
pub const CAUSE_HEADER: &str = "x-litellm-quality-router-cause";
pub const QUALITY_TIER_HEADER: &str = "x-litellm-quality-router-quality-tier";
pub const COMPLEXITY_TIER_HEADER: &str = "x-litellm-quality-router-complexity-tier";
pub const KEYWORD_HEADER: &str = "x-litellm-quality-router-keyword";

pub struct QualityStrategy {
    scorer: HeuristicCfg,
}

impl QualityStrategy {
    /// The scorer is the built-in one; it only fails to build when a default keyword is not a
    /// valid pattern.
    pub fn new() -> Result<QualityStrategy, SmartError> {
        Ok(QualityStrategy {
            scorer: HeuristicCfg::built_in().map_err(|_| SmartError::Config)?,
        })
    }
}

/// The models of `names` the caller may use, with what their groups declare and what the catalog
/// prices an input token at. An unpriced group has no cost, so within a tier it ranks after every
/// priced one and the order and then the name decide between unpriced ones.
fn models_of(cx: &SmartCtx<'_>, names: &[String]) -> Vec<QualityModel> {
    names
        .iter()
        .filter_map(|name| {
            let resolved = cx.resolve(name)?;
            let row = group_row(cx.snapshot, cx.principal, resolved.group)?;
            let prefs = row.routing_preferences.clone().unwrap_or_default();
            Some(QualityModel {
                name: name.clone(),
                quality_tier: prefs
                    .quality_tier
                    .unwrap_or(u32::from(DEFAULT_QUALITY_TIER)),
                keywords: prefs.keywords,
                order: prefs.order,
                input_cost_per_token: super::savings::input_cost_per_token(
                    cx.snapshot,
                    &group_deployments(cx.snapshot, cx.principal, resolved.group),
                ),
            })
        })
        .collect()
}

impl SmartStrategy for QualityStrategy {
    fn candidate_groups(&self, profile: &RouterProfileRow) -> Vec<String> {
        let models = match &profile.config {
            Some(RouterProfileConfig::Quality(cfg)) => cfg.available_models.clone(),
            _ => Vec::new(),
        };
        models
            .into_iter()
            .chain(profile.default_target.clone())
            .collect()
    }

    fn route<'a>(
        &'a self,
        cx: &'a SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<StrategyDecision, SmartError>> {
        Box::pin(async move {
            let RouterProfileConfig::Quality(cfg) = cx.config else {
                return Err(SmartError::Config);
            };
            let models = models_of(cx, &cfg.available_models);
            let text = last_user_text(cx.messages, usize::MAX);
            let decided = decide(
                text.as_deref(),
                &models,
                cfg,
                cx.profile.default_target.as_deref(),
                &self.scorer,
            )
            .map_err(|error| match error {
                QualityError::NoDefault | QualityError::NoModel(_) => SmartError::NoDefaultTarget,
                QualityError::UnmappedTier(_) => SmartError::Config,
            })?;
            let mut headers = vec![
                (MODEL_HEADER.to_owned(), decided.model.clone()),
                (CAUSE_HEADER.to_owned(), decided.cause.name().to_owned()),
            ];
            if let Some(tier) = decided.quality_tier {
                headers.push((QUALITY_TIER_HEADER.to_owned(), tier.to_string()));
            }
            if let Some(tier) = decided.complexity_tier {
                headers.push((COMPLEXITY_TIER_HEADER.to_owned(), tier.name().to_owned()));
            }
            if let Some(keyword) = &decided.matched_keyword {
                headers.push((KEYWORD_HEADER.to_owned(), keyword.clone()));
            }
            let mut decision = StrategyDecision::to(decided.model, decided.cause);
            decision.tier = decided.complexity_tier.map(|tier| tier.name().to_owned());
            decision.response_headers = headers;
            Ok(decision)
        })
    }
}
