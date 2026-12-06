use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, search};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const ORI_QUESTION: &str = "ori_question";
const NEED_CONTENT: &str = "need_content";

pub(super) struct DeepseekSearch;

#[derive(Deserialize)]
struct Wire {
    results: Box<RawValue>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

impl ServiceImpl for DeepseekSearch {
    fn service(&self) -> SpecService {
        SpecService::Search
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &[ORI_QUESTION, NEED_CONTENT]
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: search::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let search::Query::One(query) = request.query else {
            return Err(unsupported());
        };
        let unsupported_field = request.max_tokens.is_some()
            || request.max_tokens_per_page.is_some()
            || request.country.is_some()
            || request.search_domain_filter.is_some()
            || request.search_recency_filter.is_some()
            || request
                .extra
                .keys()
                .any(|name| name != ORI_QUESTION && name != NEED_CONTENT);
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([("query".to_owned(), Value::String(query))]);
        if let Some(count) = request.max_results {
            wire.insert("count".to_owned(), json!(count));
        }
        for name in [ORI_QUESTION, NEED_CONTENT] {
            if let Some(value) = request.extra.get(name) {
                wire.insert(name.to_owned(), value.clone());
            }
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let canonical = search::Response {
            id: None,
            results: wire.results,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn billed_queries(&self, requested: u64, response: &search::Response) -> u64 {
        match serde_json::from_str::<Vec<Value>>(response.results.get()) {
            Ok(results) if results.is_empty() => 0,
            Ok(_) | Err(_) => requested,
        }
    }
}
