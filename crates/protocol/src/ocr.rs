//! Mistral-style OCR (`POST /v1/ocr`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Extra, Nullable};

/// `document` is a `document_url`, `image_url` or `file` object, forwarded as received.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    pub model: String,
    pub document: Value,
    /// 0-based page numbers or ranges, forwarded as received; absent means every page.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_image_base64: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_limit: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_min_size: Option<u32>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Response {
    pub pages: Vec<Page>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage_info: Option<UsageInfo>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Page {
    pub index: u32,
    pub markdown: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UsageInfo {
    pub pages_processed: u64,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub doc_size_bytes: Nullable<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}
