//! OpenAI model listing (`GET /v1/models`) with the gateway's `x_litellm` extension (§8.27.2).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Number;

use crate::Extra;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<Model>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub object: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x_litellm: Option<LitellmModelInfo>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Catalog metadata attached to each listed model. Prices are per million tokens and stay
/// `Number` so the catalog's digits are not rounded through a float.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LitellmModelInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_cost_per_mtok: Option<Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_cost_per_mtok: Option<Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supported_reasoning_efforts: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<BTreeMap<String, bool>>,
    #[serde(flatten)]
    pub extra: Extra,
}
