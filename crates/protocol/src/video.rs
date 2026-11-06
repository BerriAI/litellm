//! OpenAI videos (`/v1/videos`). The create requests may be multipart (`input_reference`); these
//! types hold the text fields. `status` keeps the provider's literal.

use serde::{Deserialize, Serialize};

use crate::{Extra, Nullable, common::Page};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreateRequest {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The clip length in seconds, sent as a string (`"4"`, `"8"`, `"12"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RemixRequest {
    pub prompt: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Video {
    pub id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// The billed clip length, a string in the response too.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<u32>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub completed_at: Nullable<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

pub type VideoPage = Page<Video>;
