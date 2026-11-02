//! Types shared by more than one protocol family (OpenAI chat and Anthropic messages).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Extra;

/// Where a `document` (or Anthropic image/document block) gets its bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentSource {
    Base64 {
        media_type: String,
        data: String,
        #[serde(flatten)]
        extra: Extra,
    },
    Url {
        url: String,
        #[serde(flatten)]
        extra: Extra,
    },
    File {
        file_id: String,
        #[serde(flatten)]
        extra: Extra,
    },
    Text {
        media_type: String,
        data: String,
        #[serde(flatten)]
        extra: Extra,
    },
    /// Inline content: a string or an array of content blocks, kept as received.
    Content {
        content: Value,
        #[serde(flatten)]
        extra: Extra,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CitationsConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(flatten)]
    pub extra: Extra,
}
