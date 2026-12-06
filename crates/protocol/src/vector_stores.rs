//! OpenAI vector stores (`/v1/vector_stores`) and their files.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Extra, Nullable, common::Page};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreateRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_ids: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunking_strategy: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_after: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_after: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorStore {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The bytes the store holds, the quantity `StorageGbDays` is metered on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_counts: Option<FileCounts>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FileCounts {
    pub in_progress: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub total: u64,
    #[serde(flatten)]
    pub extra: Extra,
}

pub type VectorStorePage = Page<VectorStore>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreateFileRequest {
    pub file_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunking_strategy: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `id` is the id of the underlying file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorStoreFile {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_store_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub last_error: Nullable<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

pub type VectorStoreFilePage = Page<VectorStoreFile>;

/// `POST /v1/vector_stores/{id}/files/{file_id}`: the file's attributes are replaced. Only
/// `attributes` is accepted; any other field is refused, so nothing a client adds travels upstream.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateFileRequest {
    pub attributes: serde_json::Map<String, Value>,
}

/// `GET /v1/vector_stores/{id}/files/{file_id}/content`: the parsed text of an attached file, as
/// the provider pages it (`data` of text parts on the OpenAI wire).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorStoreFileContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_more: Option<bool>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub next_page: Nullable<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `POST /v1/vector_stores/{id}/search`. The query rides in the body, never in the URL.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchRequest {
    /// A string or an array of strings, forwarded as received.
    pub query: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filters: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_num_results: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ranking_options: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rewrite_query: Option<bool>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_query: Option<Value>,
    pub data: Vec<SearchResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_more: Option<bool>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub next_page: Nullable<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// One hit. `file_id` is the id of the file the chunk comes from.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResult {
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub file_id: Nullable<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}
