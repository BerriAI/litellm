//! DashScope rerank (reference `litellm/llms/dashscope/rerank/transformation.py`, read
//! 2026-12-04): `POST {host}/compatible-api/v1/reranks`, on the root of the deployment's host (the
//! `/compatible-mode/v1` chat base has no such route), with the documents as strings, answered
//! as `results[]` and `usage.total_tokens`, which is billed as input tokens. A body that names an
//! error `code` and no `results` is the vendor's refusal.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, rerank};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::rerank_wire::{text_of, unsupported};
use crate::exchange::{malformed, sent_failure};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const RERANK_PATH: &str = "/compatible-api/v1/reranks";

pub(super) struct DashscopeRerank;

#[derive(Deserialize)]
struct Wire {
    id: Option<String>,
    results: Option<Vec<Item>>,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct Item {
    index: u32,
    relevance_score: f64,
    document: Option<Document>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Document {
    Text(String),
    Object { text: String },
}

#[derive(Deserialize)]
struct WireUsage {
    total_tokens: Option<u64>,
}

impl ServiceImpl for DashscopeRerank {
    fn service(&self) -> SpecService {
        SpecService::Rerank
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: rerank::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.rank_fields.is_some()
            || request.max_chunks_per_doc.is_some()
            || request.max_tokens_per_doc.is_some()
            || !request.extra.is_empty();
        if unsupported_field {
            return Err(unsupported());
        }
        let documents = request
            .documents
            .iter()
            .map(text_of)
            .collect::<Result<Vec<_>, _>>()?;
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(request.model)),
            ("query".to_owned(), Value::String(request.query)),
            ("documents".to_owned(), Value::Array(documents)),
        ]);
        if let Some(top_n) = request.top_n {
            wire.insert("top_n".to_owned(), json!(top_n));
        }
        if let Some(flag) = request.return_documents {
            wire.insert("return_documents".to_owned(), json!(flag));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let Some(items) = wire.results else {
            return Err(sent_failure(UpstreamErrorClass::BadRequest));
        };
        let results = items
            .into_iter()
            .map(|item| rerank::RerankResult {
                index: item.index,
                relevance_score: item.relevance_score,
                document: item.document.map(|document| match document {
                    Document::Text(text) | Document::Object { text } => json!({ "text": text }),
                }),
                extra: Extra::new(),
            })
            .collect();
        let meta = wire
            .usage
            .and_then(|usage| usage.total_tokens)
            .map(|tokens| rerank::Meta {
                api_version: None,
                billed_units: Some(rerank::BilledUnits {
                    input_tokens: Some(tokens),
                    ..rerank::BilledUnits::default()
                }),
                extra: Extra::new(),
            });
        let canonical = rerank::Response {
            id: wire.id,
            results,
            meta,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn absolute_path(&self, _base_path: &str, _model: &str) -> Option<String> {
        Some(RERANK_PATH.to_owned())
    }
}
