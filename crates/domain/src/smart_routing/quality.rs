//! The quality router (§8.24.5): a request goes to a model of the quality tier its complexity
//! maps to, unless a keyword a model declares appears in it. Models declare their own tier,
//! keywords and priority in the routing preferences of their group.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::complexity::heuristic_v1::{self, HeuristicCfg};
use super::decision::Cause;
use super::profile::{ComplexityTier, QualityCfg};

/// What a model group declares about itself in its `routing_preferences` (§8.23.17): the quality
/// router reads the tier, the keywords and the order; the adaptive router reads the tier and the
/// request types the model is good at.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupPreferences {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_tier: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strengths: Vec<String>,
}

/// One candidate: what its group declares and what it costs per input token (unknown costs rank
/// last).
#[derive(Debug, Clone, PartialEq)]
pub struct QualityModel {
    pub name: String,
    pub quality_tier: u32,
    pub keywords: Vec<String>,
    pub order: Option<i64>,
    pub input_cost_per_token: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QualityDecision {
    pub model: String,
    pub cause: Cause,
    pub quality_tier: Option<u32>,
    pub complexity_tier: Option<ComplexityTier>,
    pub matched_keyword: Option<String>,
    pub score: Option<f64>,
    pub signals: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QualityError {
    #[error("there is no user text and no default model")]
    NoDefault,
    #[error("complexity tier {0} is not in complexity_to_quality")]
    UnmappedTier(&'static str),
    #[error("no model is available for quality tier {0} and no default model is configured")]
    NoModel(u32),
}

fn order_key(model: &QualityModel) -> f64 {
    model.order.map_or(f64::INFINITY, |order| order as f64)
}

fn cost_key(model: &QualityModel) -> f64 {
    model.input_cost_per_token.unwrap_or(f64::INFINITY)
}

fn compare_floats(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// Within a tier: explicit order, then cheaper, then name.
fn within_tier(a: &QualityModel, b: &QualityModel) -> Ordering {
    compare_floats(order_key(a), order_key(b))
        .then_with(|| compare_floats(cost_key(a), cost_key(b)))
        .then_with(|| a.name.cmp(&b.name))
}

/// Among models whose keyword matched: highest tier first, then [`within_tier`].
fn keyword_tie_break(a: &QualityModel, b: &QualityModel) -> Ordering {
    b.quality_tier
        .cmp(&a.quality_tier)
        .then_with(|| within_tier(a, b))
}

/// The model whose declared keyword occurs in `text` (case-insensitive substring); ties between
/// models are broken by quality tier descending, order ascending, input cost ascending, name.
fn keyword_override<'a>(
    text: &str,
    models: &'a [QualityModel],
) -> Option<(&'a QualityModel, String)> {
    let lowered = text.to_lowercase();
    models
        .iter()
        .filter_map(|model| {
            model
                .keywords
                .iter()
                .map(|keyword| keyword.to_lowercase())
                .find(|keyword| !keyword.is_empty() && lowered.contains(keyword.as_str()))
                .map(|keyword| (model, keyword))
        })
        .min_by(|(a, _), (b, _)| keyword_tie_break(a, b))
}

fn first_name<'a>(members: &[&'a QualityModel]) -> Option<&'a str> {
    members.first().map(|model| model.name.as_str())
}

/// The model for a quality tier: the tier itself, else the nearest higher tier that has a model,
/// else the nearest lower one, else the default.
fn model_for_tier<'a>(
    tier: u32,
    models: &'a [QualityModel],
    default: Option<&'a str>,
) -> Result<&'a str, QualityError> {
    let mut by_tier: BTreeMap<u32, Vec<&QualityModel>> = BTreeMap::new();
    for model in models {
        by_tier.entry(model.quality_tier).or_default().push(model);
    }
    for members in by_tier.values_mut() {
        members.sort_by(|a, b| within_tier(a, b));
    }
    by_tier
        .get(&tier)
        .and_then(|members| first_name(members))
        .or_else(|| {
            by_tier
                .range(tier.saturating_add(1)..)
                .find_map(|(_, members)| first_name(members))
        })
        .or_else(|| {
            by_tier
                .range(..tier)
                .rev()
                .find_map(|(_, members)| first_name(members))
        })
        .or(default)
        .ok_or(QualityError::NoModel(tier))
}

/// Routes `text`, the newest user text, `None` when the request has none. Without user text the
/// default is used. Otherwise a keyword match decides, and failing that the heuristic scorer's
/// complexity tier is mapped through `complexity_to_quality` to a quality tier.
pub fn decide(
    text: Option<&str>,
    models: &[QualityModel],
    cfg: &QualityCfg,
    default: Option<&str>,
    scorer: &HeuristicCfg,
) -> Result<QualityDecision, QualityError> {
    let Some(text) = text else {
        let model = default.ok_or(QualityError::NoDefault)?;
        return Ok(QualityDecision {
            model: model.to_owned(),
            cause: Cause::DefaultFallback,
            quality_tier: None,
            complexity_tier: None,
            matched_keyword: None,
            score: None,
            signals: Vec::new(),
        });
    };
    if let Some((model, keyword)) = keyword_override(text, models) {
        return Ok(QualityDecision {
            model: model.name.clone(),
            cause: Cause::Keyword,
            quality_tier: Some(model.quality_tier),
            complexity_tier: None,
            matched_keyword: Some(keyword),
            score: None,
            signals: Vec::new(),
        });
    }
    let (scored, classified) = heuristic_v1::classify(text, scorer);
    let quality = cfg
        .complexity_to_quality
        .get(&classified.tier)
        .copied()
        .ok_or(QualityError::UnmappedTier(classified.tier.name()))?;
    let quality = u32::from(quality);
    let model = model_for_tier(quality, models, default)?;
    Ok(QualityDecision {
        model: model.to_owned(),
        cause: Cause::QualityTier,
        quality_tier: Some(quality),
        complexity_tier: Some(classified.tier),
        matched_keyword: None,
        signals: scored.signals(),
        score: Some(scored.total),
    })
}
