//! Perplexity-shaped search (`POST /v1/search`, design §8.23.9). `query` is one string or an
//! array of strings and every query is one billed unit.

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::Extra;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Query {
    One(String),
    Many(Vec<String>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    pub query: Query,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_results: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens_per_page: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_domain_filter: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_recency_filter: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Request {
    pub fn query_count(&self) -> u64 {
        match &self.query {
            Query::One(_) => 1,
            Query::Many(queries) => u64::try_from(queries.len()).unwrap_or(u64::MAX),
        }
    }
}

/// `results` is forwarded as received: its nesting depends on whether one query or several were
/// sent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Response {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub results: Box<RawValue>,
    #[serde(flatten)]
    pub extra: Extra,
}
