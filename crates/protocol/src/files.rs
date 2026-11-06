//! OpenAI files (`/v1/files`). `POST /v1/files` is multipart; [`CreateRequest`] holds its text
//! fields, the `file` part is carried by the streaming multipart layer.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Extra, Nullable, common::Page};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreateRequest {
    pub purpose: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_after: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct File {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub expires_at: Nullable<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

pub type FilePage = Page<File>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeleteResponse {
    pub id: String,
    pub deleted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}
