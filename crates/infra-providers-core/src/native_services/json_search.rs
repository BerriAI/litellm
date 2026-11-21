//! The search services whose upstream takes one JSON object over POST and answers one JSON object
//! (design §7.4.2, §8.23.9). A provider is a `JsonSearch` table: the field its query goes under,
//! where the result count goes and the most it may be, which other fields a client may pass, the
//! fields it is fixed to and where the results are in the answer. Anything the table does not name
//! is refused before it is sent, so a field the vendor's page does not show never reaches the
//! vendor. A search is billed as one flat query unit, so no field that moves the vendor's own price
//! (a deeper search, raw page content, more sources, a larger count) is passed: the cheapest tier is
//! fixed and the count is capped.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, search};
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

pub(super) struct JsonSearch {
    /// The field the one query goes under, several queries are refused.
    pub query: &'static str,
    /// The field the result count goes under.
    pub max_results: &'static str,
    /// The most results a call may ask for: the flat per-query price covers no more, so a larger
    /// count is refused, not clamped.
    pub max_results_cap: u32,
    /// The fields a client may pass besides the query and the count.
    pub extras: &'static [&'static str],
    /// Fields the service always sends, with a string value. They pin a tier or depth the vendor
    /// prices higher at its other values.
    pub fixed: &'static [(&'static str, &'static str)],
    /// JSON pointer of the results in the answer.
    pub results: &'static str,
    pub id: Option<&'static str>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

impl JsonSearch {
    fn extras_ok(&self, extra: &Extra) -> bool {
        extra
            .keys()
            .all(|name| self.extras.contains(&name.as_str()))
    }
}

impl ServiceImpl for JsonSearch {
    fn service(&self) -> SpecService {
        SpecService::Search
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: search::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.max_tokens.is_some()
            || request.max_tokens_per_page.is_some()
            || request.country.is_some()
            || request.search_domain_filter.is_some()
            || request.search_recency_filter.is_some()
            || request
                .max_results
                .is_some_and(|count| count > self.max_results_cap)
            || !self.extras_ok(&request.extra);
        if unsupported_field {
            return Err(unsupported());
        }
        let search::Query::One(query) = request.query else {
            return Err(unsupported());
        };
        let mut wire = Map::new();
        wire.insert(self.query.to_owned(), Value::String(query));
        if let Some(count) = request.max_results {
            wire.insert(self.max_results.to_owned(), json!(count));
        }
        for (name, value) in request.extra.iter() {
            wire.insert(name.clone(), value.clone());
        }
        for (name, value) in self.fixed {
            wire.insert((*name).to_owned(), Value::String((*value).to_owned()));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Value = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let results = wire.pointer(self.results).ok_or_else(malformed)?;
        let id = self
            .id
            .and_then(|pointer| wire.pointer(pointer))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let canonical = search::Response {
            id,
            results: serde_json::value::to_raw_value(results).map_err(|_| malformed())?,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
