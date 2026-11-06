//! Anthropic skills (`/v1/skills`). `POST /v1/skills` is multipart; [`CreateRequest`] holds its
//! text field, the `files[]` parts are carried by the streaming multipart layer.

use serde::{Deserialize, Serialize};

use crate::{Extra, Nullable};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CreateRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `source.type` is `custom`, `anthropic`, `anthropic_example` or `plugin`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_version_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ListResponse {
    pub data: Vec<Skill>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_more: Option<bool>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub next_page: Nullable<String>,
    #[serde(flatten)]
    pub extra: Extra,
}
