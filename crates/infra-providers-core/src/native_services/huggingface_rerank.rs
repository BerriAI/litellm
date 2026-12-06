//! Hugging Face rerank (reference `litellm/llms/huggingface/rerank/transformation.py`, read
//! 2026-12-04): the text-embeddings-inference `/rerank` route of a dedicated endpoint, below the
//! deployment's own base. The documents go as `texts`, `return_documents` as `return_text`, the
//! answer is a bare list of `{index, score, text?}` and one search unit is billed per call (the
//! reference's own accounting, the answer carries no usage).

use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, rerank};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::rerank_wire::{text_of, unsupported};
use crate::exchange::malformed;
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const TRUNCATE: &str = "truncate";
const TRUNCATION_DIRECTION: &str = "truncation_direction";
const DIRECTIONS: [&str; 2] = ["Left", "Right"];

pub(super) struct HuggingfaceRerank;

#[derive(Deserialize)]
struct Item {
    index: u32,
    score: f64,
    text: Option<String>,
}

/// Whether an extra field is one the vendor takes, typed as it takes it.
fn is_supported_extra(name: &str, value: &Value) -> bool {
    match name {
        TRUNCATE => value.is_boolean(),
        TRUNCATION_DIRECTION => value
            .as_str()
            .is_some_and(|direction| DIRECTIONS.contains(&direction)),
        _ => false,
    }
}

impl ServiceImpl for HuggingfaceRerank {
    fn service(&self) -> SpecService {
        SpecService::Rerank
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &[TRUNCATE, TRUNCATION_DIRECTION]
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
            || request
                .extra
                .iter()
                .any(|(name, value)| !is_supported_extra(name, value));
        if unsupported_field {
            return Err(unsupported());
        }
        let texts = request
            .documents
            .iter()
            .map(text_of)
            .collect::<Result<Vec<_>, _>>()?;
        let mut wire = Map::from_iter([
            ("raw_scores".to_owned(), Value::Bool(false)),
            (TRUNCATION_DIRECTION.to_owned(), json!("Right")),
            ("query".to_owned(), Value::String(request.query)),
            ("texts".to_owned(), Value::Array(texts)),
        ]);
        if let Some(top_n) = request.top_n {
            wire.insert("top_n".to_owned(), json!(top_n));
        }
        if let Some(flag) = request.return_documents {
            wire.insert("return_text".to_owned(), json!(flag));
        }
        wire.extend(request.extra);
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let items: Vec<Item> = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let results = items
            .into_iter()
            .map(|item| rerank::RerankResult {
                index: item.index,
                relevance_score: item.score,
                document: item.text.map(|text| json!({ "text": text })),
                extra: Extra::new(),
            })
            .collect();
        let canonical = rerank::Response {
            id: None,
            results,
            meta: Some(rerank::Meta {
                api_version: None,
                billed_units: Some(rerank::BilledUnits {
                    search_units: Some(1),
                    ..rerank::BilledUnits::default()
                }),
                extra: Extra::new(),
            }),
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
