//! Agent-to-Agent (A2A) protocol subset (design §7.1, D19).
//!
//! Only the fields needed for bridging are defined. Unknown fields are preserved in `extra`.

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::Extra;

pub const KNOWN_FIELDS: &[&str] = &["messages", "task", "context"];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub parts: Vec<Part>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Part {
    Text { text: String },
    Data { data: String },
    File { file_id: String },
    Other(Box<RawValue>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Task {
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Box<RawValue>>>,
    #[serde(flatten)]
    pub extra: Extra,
}
