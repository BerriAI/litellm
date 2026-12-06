//! NVIDIA NIM rerank (reference `litellm/llms/nvidia_nim/rerank/{transformation,
//! ranking_transformation,common_utils}.py`, read 2026-12-05). A model is served at
//! `{host}/v1/retrieval/{model}/reranking`, a model named `ranking/{model}` at `{host}/v1/ranking`,
//! both on the deployment's host with a trailing `/v1` of its base dropped. The body names the
//! model with `_` read as `.` (the route keeps `llama-3_2`, the body takes `llama-3.2`), the query
//! as `{text}` and the documents as `{text}` passages; the answer is `rankings[]` of
//! `{index, logit}`. One query is billed per call (the catalog prices it at 0.0).
//!
//! Refused before sending, unlike the reference: `top_n` on the ranking route (the vendor rejects
//! `top_k` there and the reference cuts the answer itself), `return_documents: true` (the answer
//! carries no text, the reference copies it back from the request), image passages (the vendor
//! would fetch the client's address), and every field the vendor does not take.

use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, rerank};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::rerank_wire::{is_model_path, text_of, unsupported};
use crate::exchange::malformed;
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const RANKING_PREFIX: &str = "ranking/";
const VERSION_SUFFIX: &str = "/v1";
const TRUNCATE: &str = "truncate";
const TRUNCATIONS: [&str; 2] = ["NONE", "END"];

pub(super) struct NvidiaNimRerank;

#[derive(Deserialize)]
struct Wire {
    rankings: Vec<Ranking>,
    id: Option<String>,
}

#[derive(Deserialize)]
struct Ranking {
    index: u32,
    logit: f64,
}

/// The model of the ranking route, when `model` names it.
fn ranking_model(model: &str) -> Option<&str> {
    model.strip_prefix(RANKING_PREFIX)
}

/// The model as the body names it.
fn body_model(model: &str) -> String {
    ranking_model(model).unwrap_or(model).replace('_', ".")
}

impl ServiceImpl for NvidiaNimRerank {
    fn service(&self) -> SpecService {
        SpecService::Rerank
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &[TRUNCATE]
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: rerank::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let ranking = ranking_model(&request.model).is_some();
        let unsupported_field = (ranking && request.top_n.is_some())
            || request.return_documents == Some(true)
            || request.rank_fields.is_some()
            || request.max_chunks_per_doc.is_some()
            || request.max_tokens_per_doc.is_some()
            || request.extra.iter().any(|(name, value)| {
                name != TRUNCATE
                    || !value
                        .as_str()
                        .is_some_and(|truncate| TRUNCATIONS.contains(&truncate))
            });
        if unsupported_field {
            return Err(unsupported());
        }
        let passages = request
            .documents
            .iter()
            .map(|document| text_of(document).map(|text| json!({ "text": text })))
            .collect::<Result<Vec<_>, _>>()?;
        let mut wire = Map::from_iter([
            (
                "model".to_owned(),
                Value::String(body_model(&request.model)),
            ),
            ("query".to_owned(), json!({ "text": request.query })),
            ("passages".to_owned(), Value::Array(passages)),
        ]);
        if let Some(top_n) = request.top_n {
            wire.insert("top_k".to_owned(), json!(top_n));
        }
        wire.extend(request.extra);
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let results = wire
            .rankings
            .into_iter()
            .map(|ranking| rerank::RerankResult {
                index: ranking.index,
                relevance_score: ranking.logit,
                document: None,
                extra: Extra::new(),
            })
            .collect();
        let canonical = rerank::Response {
            id: wire.id,
            results,
            meta: None,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn serves_model(&self, model: &str) -> bool {
        is_model_path(ranking_model(model).unwrap_or(model))
    }

    fn absolute_path(&self, base_path: &str, model: &str) -> Option<String> {
        let trimmed = base_path.trim_end_matches('/');
        let host_path = trimmed.strip_suffix(VERSION_SUFFIX).unwrap_or(trimmed);
        Some(match ranking_model(model) {
            Some(_) => format!("{host_path}{VERSION_SUFFIX}/ranking"),
            None => format!("{host_path}{VERSION_SUFFIX}/retrieval/{model}/reranking"),
        })
    }
}
