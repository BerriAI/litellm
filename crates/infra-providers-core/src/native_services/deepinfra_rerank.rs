//! DeepInfra rerank (reference `litellm/llms/deepinfra/rerank/transformation.py`, read
//! 2026-12-04). The inference route is `{host}/v1/inference/{model}`, beside the `/v1/openai`
//! chat base, and the model's own `owner/name` path is part of it. The body repeats the query for
//! every document, the answer is one score per document in request order and the input tokens
//! are what is billed. The vendor does not take `top_n` or `return_documents`, and a `webhook`
//! (the answer would go to the client's URL) or `service_tier` (priced apart) is not forwarded.

use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, rerank};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::rerank_wire::{text_of, unsupported};
use crate::exchange::malformed;
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const OPENAI_SUFFIX: &str = "/openai";
const INFERENCE: &str = "/inference/";
const INSTRUCTION: &str = "instruction";

pub(super) struct DeepinfraRerank;

#[derive(Deserialize)]
struct Wire {
    scores: Vec<f64>,
    input_tokens: Option<u64>,
    request_id: Option<String>,
}

/// A model path of plain `owner/name` segments: letters, digits, `-`, `_` and `.`, none of them
/// `.` or `..`.
fn is_model_path(model: &str) -> bool {
    model.split('/').all(|segment| {
        !matches!(segment, "" | "." | "..")
            && segment
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    })
}

impl ServiceImpl for DeepinfraRerank {
    fn service(&self) -> SpecService {
        SpecService::Rerank
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: rerank::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.top_n.is_some()
            || request.return_documents.is_some()
            || request.rank_fields.is_some()
            || request.max_chunks_per_doc.is_some()
            || request.max_tokens_per_doc.is_some()
            || request
                .extra
                .iter()
                .any(|(name, value)| name != INSTRUCTION || !value.is_string());
        if unsupported_field {
            return Err(unsupported());
        }
        let documents = request
            .documents
            .iter()
            .map(text_of)
            .collect::<Result<Vec<_>, _>>()?;
        let queries = vec![Value::String(request.query); documents.len()];
        let mut wire = Map::from_iter([
            ("queries".to_owned(), Value::Array(queries)),
            ("documents".to_owned(), Value::Array(documents)),
        ]);
        if let Some(instruction) = request.extra.get(INSTRUCTION) {
            wire.insert(INSTRUCTION.to_owned(), instruction.clone());
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let meta = wire.input_tokens.map(|tokens| rerank::Meta {
            api_version: None,
            billed_units: Some(rerank::BilledUnits {
                input_tokens: Some(tokens),
                ..rerank::BilledUnits::default()
            }),
            extra: Extra::new(),
        });
        let results = wire
            .scores
            .into_iter()
            .enumerate()
            .map(|(index, score)| {
                Ok(rerank::RerankResult {
                    index: u32::try_from(index).map_err(|_| malformed())?,
                    relevance_score: score,
                    document: None,
                    extra: Extra::new(),
                })
            })
            .collect::<Result<Vec<_>, UpstreamError>>()?;
        let canonical = rerank::Response {
            id: wire.request_id,
            results,
            meta,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn serves_model(&self, model: &str) -> bool {
        is_model_path(model)
    }

    fn absolute_path(&self, base_path: &str, model: &str) -> Option<String> {
        let trimmed = base_path.trim_end_matches('/');
        let host_path = trimmed.strip_suffix(OPENAI_SUFFIX).unwrap_or(trimmed);
        Some(format!("{host_path}{INFERENCE}{model}"))
    }
}
