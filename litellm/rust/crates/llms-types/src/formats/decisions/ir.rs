//! Provider-neutral request, answer, and usage values shared by decision adapters.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub enum DecisionQuestionKind {
    /// A binary predicate decision.
    Predicate,
    /// A selection among named options.
    Choice,
    /// A rating against ordered levels.
    Score,
    /// A bounding-box extraction.
    Box,
}

/// One option accepted by a choice question.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionChoice {
    pub value: Value,
    pub description: Option<Value>,
}

/// One ordered level accepted by a score question.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionScoreLevel {
    pub label: Value,
    pub description: Option<Value>,
}

/// A normalized question with caller order retained.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRQuestion {
    pub kind: DecisionQuestionKind,
    pub name: Option<String>,
    pub instructions: Option<Value>,
    pub criteria: Option<Value>,
    pub choices: Vec<DecisionChoice>,
    pub levels: Vec<DecisionScoreLevel>,
}

/// Input variant retained so adapters distinguish SystemOne state from OpenAI messages.
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsIRInput {
    OpenAi(Value),
    SystemOne(Value),
}

/// A normalized provider request.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRRequest {
    pub input: DecisionsIRInput,
    pub questions: Vec<DecisionsIRQuestion>,
    pub safety_identifier: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_options: Option<Value>,
}

/// The normalized answer returned for one question.
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsIRAnswerKind {
    Predicate {
        probability: f64,
    },
    Choice {
        choice: Value,
        confidence: Option<f64>,
        probabilities: BTreeMap<String, f64>,
    },
    Score {
        score: f64,
        confidence: Option<f64>,
        legend: BTreeMap<String, Value>,
        probabilities: BTreeMap<String, f64>,
    },
    Box {
        value: Value,
        confidence: Option<f64>,
    },
    Refusal,
}

/// An answer paired with its optional public name.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRAnswer {
    pub name: Option<String>,
    pub value: DecisionsIRAnswerKind,
}

/// Token counts returned by a provider.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct DecisionsIRUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
}

/// A provider response normalized to the original question order.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsIRResponse {
    pub model: Option<String>,
    pub answers: Vec<DecisionsIRAnswer>,
    pub usage: Option<DecisionsIRUsage>,
    pub extra: BTreeMap<String, Value>,
}
