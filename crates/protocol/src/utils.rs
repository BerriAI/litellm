//! The gateway's own `/v1/utils/*` tool endpoints (design §8.2, Appendix A.4.1). They have no
//! upstream API: the shapes below follow the design text.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::Extra;

/// Any protocol body plus the `model` whose tokenizer counts it; the body fields stay in `extra`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenCounterRequest {
    pub model: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountMethod {
    Exact,
    Estimated,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenCounterResponse {
    pub tokens: u64,
    pub method: CountMethod,
    pub tokenizer: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// An OpenAI-format request and the `model` group it would be sent to; the request fields stay
/// in `extra`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformRequest {
    pub model: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// The parameter support of a model group: what every deployment accepts (`intersection`), what
/// at least one accepts (`union`), and the group's `unsupported_params` policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SupportedParams {
    pub model: String,
    pub intersection: Vec<String>,
    pub union: Vec<String>,
    pub unsupported_params: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// The `x_litellm` extension of a model entry (§8.27.2).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelInfo {
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub capabilities: BTreeMap<String, bool>,
    #[serde(flatten)]
    pub extra: Extra,
}
