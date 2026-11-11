use std::collections::BTreeMap;

use bytes::Bytes;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::moderations;
use serde::Deserialize;
use serde_json::Value;

use crate::exchange::malformed;
use crate::services::ServiceImpl;
use crate::spec::SpecService;

pub(super) struct MistralModerations;

#[derive(Deserialize)]
struct Wire {
    id: String,
    model: String,
    results: Vec<Scored>,
}

#[derive(Deserialize)]
struct Scored {
    categories: BTreeMap<String, bool>,
    category_scores: BTreeMap<String, f64>,
}

impl ServiceImpl for MistralModerations {
    fn service(&self) -> SpecService {
        SpecService::Moderations
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        Ok(request)
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let results = wire
            .results
            .into_iter()
            .map(|scored| moderations::ModerationResult {
                flagged: scored.categories.values().any(|set| *set),
                categories: scored.categories,
                category_scores: scored.category_scores,
                extra: BTreeMap::new(),
            })
            .collect();
        let response = moderations::Response {
            id: wire.id,
            model: wire.model,
            results,
            extra: BTreeMap::new(),
        };
        serde_json::to_vec(&response)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
