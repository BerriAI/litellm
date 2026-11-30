use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, rerank};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

pub(super) struct ListRerank {
    pub top: &'static str,
    pub results: &'static str,
}

#[derive(Deserialize)]
struct Wire {
    usage: Option<WireUsage>,
    id: Option<String>,
}

#[derive(Deserialize)]
struct Item {
    index: u32,
    relevance_score: f64,
    document: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    total_tokens: Option<u64>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn text_of(document: &Value) -> Result<Value, UpstreamError> {
    match document {
        Value::String(_) => Ok(document.clone()),
        Value::Object(fields) if fields.len() == 1 => match fields.get("text") {
            Some(text @ Value::String(_)) => Ok(text.clone()),
            _ => Err(unsupported()),
        },
        _ => Err(unsupported()),
    }
}

impl ServiceImpl for ListRerank {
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
            wire.insert(self.top.to_owned(), json!(top_n));
        }
        if let Some(flag) = request.return_documents {
            wire.insert("return_documents".to_owned(), json!(flag));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Value = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let items: Vec<Item> = wire
            .pointer(self.results)
            .cloned()
            .and_then(|items| serde_json::from_value(items).ok())
            .ok_or_else(malformed)?;
        let wire: Wire = serde_json::from_value(wire).map_err(|_| malformed())?;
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
        let results = items
            .into_iter()
            .map(|item| rerank::RerankResult {
                index: item.index,
                relevance_score: item.relevance_score,
                document: item.document.map(|text| json!({ "text": text })),
                extra: Extra::new(),
            })
            .collect();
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
}
