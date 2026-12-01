//! Semantic tool discovery settings and ranking (design §8.10.11). Settings are global with one
//! optional override per organization, and an override can only narrow what the platform set.

use serde::{Deserialize, Serialize};

pub const MAX_TOP_K: u32 = 100;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticFilterSettings {
    pub enabled: bool,
    pub embedding_model_group: Option<String>,
    pub top_k: u32,
    pub similarity_threshold: f32,
    pub min_tools: u32,
}

impl Default for SemanticFilterSettings {
    fn default() -> SemanticFilterSettings {
        SemanticFilterSettings {
            enabled: false,
            embedding_model_group: None,
            top_k: 10,
            similarity_threshold: 0.3,
            min_tools: 20,
        }
    }
}

/// What an organization overrides. The embedding model group is not overridable: it decides which
/// model the platform pays for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticFilterOverride {
    pub enabled: Option<bool>,
    pub top_k: Option<u32>,
    pub similarity_threshold: Option<f32>,
    pub min_tools: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SettingsInvalid {
    #[error("`top_k` must be between 1 and {MAX_TOP_K}")]
    TopK,
    #[error("`similarity_threshold` must be between 0 and 1")]
    Threshold,
    #[error("`min_tools` must be at least 1")]
    MinTools,
    #[error("`embedding_model_group` must not be empty")]
    ModelGroup,
    #[error("`enabled` needs an `embedding_model_group`")]
    EnabledWithoutModelGroup,
    #[error("`{0}` of an organization may only narrow the platform setting")]
    WidensGlobal(&'static str),
    #[error("every allowed client needs a non-empty alias and a distinct non-empty value")]
    AllowedClient,
    #[error("an enabled client allowlist needs at least one allowed client")]
    EmptyAllowlist,
}

impl SemanticFilterSettings {
    pub fn validate(&self) -> Result<(), SettingsInvalid> {
        if !(1..=MAX_TOP_K).contains(&self.top_k) {
            return Err(SettingsInvalid::TopK);
        }
        if !(0.0..=1.0).contains(&self.similarity_threshold) {
            return Err(SettingsInvalid::Threshold);
        }
        if self.min_tools == 0 {
            return Err(SettingsInvalid::MinTools);
        }
        match &self.embedding_model_group {
            Some(group) if group.trim().is_empty() => Err(SettingsInvalid::ModelGroup),
            None if self.enabled => Err(SettingsInvalid::EnabledWithoutModelGroup),
            _ => Ok(()),
        }
    }

    /// The settings an organization runs under: the platform's, narrowed by its override.
    pub fn narrowed_by(
        &self,
        over: &SemanticFilterOverride,
    ) -> Result<SemanticFilterSettings, SettingsInvalid> {
        let enabled = over.enabled.unwrap_or(self.enabled);
        if enabled && !self.enabled {
            return Err(SettingsInvalid::WidensGlobal("enabled"));
        }
        let top_k = over.top_k.unwrap_or(self.top_k);
        if top_k > self.top_k {
            return Err(SettingsInvalid::WidensGlobal("top_k"));
        }
        let similarity_threshold = over
            .similarity_threshold
            .unwrap_or(self.similarity_threshold);
        if similarity_threshold < self.similarity_threshold {
            return Err(SettingsInvalid::WidensGlobal("similarity_threshold"));
        }
        let min_tools = over.min_tools.unwrap_or(self.min_tools);
        if min_tools < self.min_tools {
            return Err(SettingsInvalid::WidensGlobal("min_tools"));
        }
        let narrowed = SemanticFilterSettings {
            enabled,
            embedding_model_group: self.embedding_model_group.clone(),
            top_k,
            similarity_threshold,
            min_tools,
        };
        narrowed.validate()?;
        Ok(narrowed)
    }
}

/// Cosine similarity, `None` when the vectors differ in length, are empty, hold a non-finite
/// value or have no length.
pub fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut norm_a, mut norm_b) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denominator = norm_a.sqrt() * norm_b.sqrt();
    let value = dot / denominator;
    (denominator > 0.0 && value.is_finite()).then_some(value.clamp(-1.0, 1.0))
}

/// The names of the `top_k` candidates most similar to `query`, best first, that reach
/// `threshold`. A candidate whose vector cannot be compared is left out.
pub fn select_top_k(
    query: &[f32],
    candidates: &[(String, Vec<f32>)],
    top_k: usize,
    threshold: f32,
) -> Vec<String> {
    let mut scored: Vec<(&str, f32)> = candidates
        .iter()
        .filter_map(|(name, vector)| Some((name.as_str(), cosine(query, vector)?)))
        .filter(|(_, score)| *score >= threshold)
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    scored
        .into_iter()
        .take(top_k)
        .map(|(name, _)| name.to_owned())
        .collect()
}

impl SemanticFilterSettings {
    /// The settings an organization runs under when its stored override is read against the
    /// current platform setting: a platform change that narrows after the override was written
    /// wins, so an old override can never run wider than the platform allows.
    pub fn clamped_by(&self, over: &SemanticFilterOverride) -> SemanticFilterSettings {
        SemanticFilterSettings {
            enabled: self.enabled && over.enabled.unwrap_or(true),
            embedding_model_group: self.embedding_model_group.clone(),
            top_k: over.top_k.map_or(self.top_k, |k| k.min(self.top_k)),
            similarity_threshold: over
                .similarity_threshold
                .map_or(self.similarity_threshold, |t| {
                    t.max(self.similarity_threshold)
                }),
            min_tools: over
                .min_tools
                .map_or(self.min_tools, |m| m.max(self.min_tools)),
        }
    }
}
