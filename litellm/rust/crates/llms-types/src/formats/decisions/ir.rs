//! The one Decisions model both request formats read into and every provider writes from

use std::collections::BTreeSet;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use super::{
    json::DecisionsJson,
    media::{DecisionsAsset, DecisionsBox, DecisionsMedia},
    openai::{
        OpenAIChoiceValue, OpenAIDecisionCacheWriteTokensDetails, OpenAIDecisionInputMessage,
        OpenAIDecisionPromptCacheOptions,
    },
    systemone::NoulCriteria,
};

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsIRInput {
    State {
        state: DecisionsJson,
        images: Vec<DecisionsMedia>,
    },
    Messages(Vec<OpenAIDecisionInputMessage>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRPredicateQuestion {
    pub name: Option<String>,
    pub instructions: Option<DecisionsJson>,
    pub criteria: Option<NoulCriteria>,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRChoiceOption {
    pub value: OpenAIChoiceValue,
    pub description: Option<DecisionsJson>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRChoiceQuestion {
    pub name: Option<String>,
    pub instructions: Option<DecisionsJson>,
    pub choices: Vec<DecisionsIRChoiceOption>,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRScoreLevel {
    pub label: DecisionsJson,
    pub description: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRScoreQuestion {
    pub name: Option<String>,
    pub instructions: Option<DecisionsJson>,
    pub levels: Vec<DecisionsIRScoreLevel>,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRBoxQuestion {
    pub name: Option<String>,
    pub instructions: DecisionsJson,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsIRQuestion {
    Predicate(DecisionsIRPredicateQuestion),
    Choice(DecisionsIRChoiceQuestion),
    Score(DecisionsIRScoreQuestion),
    Box(DecisionsIRBoxQuestion),
}

impl DecisionsIRQuestion {
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Predicate(question) => question.name.as_deref(),
            Self::Choice(question) => question.name.as_deref(),
            Self::Score(question) => question.name.as_deref(),
            Self::Box(question) => question.name.as_deref(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRRequest {
    pub input: DecisionsIRInput,
    pub questions: Vec<DecisionsIRQuestion>,
    pub safety_identifier: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_options: Option<OpenAIDecisionPromptCacheOptions>,
    pub assets: IndexMap<String, DecisionsAsset>,
    pub audio: Vec<DecisionsMedia>,
    pub videos: Vec<DecisionsMedia>,
    pub documents: Vec<DecisionsMedia>,
    pub drop_params: bool,
    /// Where among the caller's images, counted from 1, `drop_params` left one out
    pub dropped_image_positions: BTreeSet<usize>,
    pub provider_fields: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRPredicateAnswer {
    pub probability: f64,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRChoiceProbability {
    pub value: OpenAIChoiceValue,
    pub probability: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRChoiceAnswer {
    pub choice: OpenAIChoiceValue,
    pub confidence: Option<f64>,
    pub probabilities: Vec<DecisionsIRChoiceProbability>,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRMultiChoiceAnswer {
    pub choices: Vec<OpenAIChoiceValue>,
    pub probabilities: Vec<DecisionsIRChoiceProbability>,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRScoreProbability {
    pub value: i64,
    pub label: DecisionsJson,
    pub probability: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRScoreAnswer {
    pub score: f64,
    pub confidence: Option<f64>,
    pub probabilities: Vec<DecisionsIRScoreProbability>,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRBoxAnswer {
    /// None when the provider found no such object in the image
    pub region: Option<DecisionsBox>,
    pub confidence: Option<f64>,
    pub found: Option<f64>,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsIRAnswer {
    Predicate(DecisionsIRPredicateAnswer),
    Choice(DecisionsIRChoiceAnswer),
    MultiChoice(DecisionsIRMultiChoiceAnswer),
    Score(DecisionsIRScoreAnswer),
    Box(DecisionsIRBoxAnswer),
    Refusal,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecisionsIRUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_write_tokens_details: Option<OpenAIDecisionCacheWriteTokensDetails>,
    pub reasoning_tokens: u64,
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRResponse {
    pub model: Option<String>,
    pub answers: Vec<DecisionsIRAnswer>,
    pub usage: Option<DecisionsIRUsage>,
    pub extra: Map<String, Value>,
    pub reported_cost: Option<f64>,
}
