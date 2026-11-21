//! The search services whose upstream takes one JSON object over POST and answers one JSON object
//! (design §7.4.2, §8.23.9). A provider is a `JsonSearch` table: the field its query goes under,
//! where the result count goes, which other fields a client may pass, the fields it is fixed to and
//! where the results are in the answer. Anything the table does not name is refused before it is
//! sent, so a field the vendor's page does not show never reaches the vendor.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, search};
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

/// How the query of a request is sent.
#[derive(Clone, Copy)]
pub(super) enum QueryField {
    /// One string; several queries are refused.
    One(&'static str),
    /// A list of strings; one query is a list of one.
    Many(&'static str),
}

pub(super) struct JsonSearch {
    pub query: QueryField,
    /// The field the result count goes under, a dot names a nested object.
    pub max_results: Option<&'static str>,
    /// The fields a client may pass besides the query and the count.
    pub extras: &'static [&'static str],
    /// Extras the vendor requires and has no default for: a request without one is refused.
    pub required: &'static [&'static str],
    /// Fields the service always sends, with a string value.
    pub fixed: &'static [(&'static str, &'static str)],
    /// JSON pointer of the results in the answer.
    pub results: &'static str,
    pub id: Option<&'static str>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn put(wire: &mut Map<String, Value>, path: &str, value: Value) {
    match path.split_once('.') {
        None => {
            wire.insert(path.to_owned(), value);
        }
        Some((head, rest)) => {
            let inner = wire
                .entry(head.to_owned())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Value::Object(map) = inner {
                put(map, rest, value);
            }
        }
    }
}

impl JsonSearch {
    fn query_value(&self, query: search::Query) -> Result<(&'static str, Value), UpstreamError> {
        match (self.query, query) {
            (QueryField::One(field), search::Query::One(query)) => {
                Ok((field, Value::String(query)))
            }
            (QueryField::Many(field), search::Query::One(query)) => Ok((field, json!([query]))),
            (QueryField::Many(field), search::Query::Many(queries)) => Ok((field, json!(queries))),
            (QueryField::One(_), search::Query::Many(_)) => Err(unsupported()),
        }
    }

    fn extras_ok(&self, extra: &Extra) -> bool {
        extra
            .keys()
            .all(|name| self.extras.contains(&name.as_str()))
            && self.required.iter().all(|name| extra.contains_key(*name))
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
            || !self.extras_ok(&request.extra);
        if unsupported_field {
            return Err(unsupported());
        }
        let (field, query) = self.query_value(request.query)?;
        let mut wire = Map::new();
        wire.insert(field.to_owned(), query);
        if let Some(count) = request.max_results {
            let path = self.max_results.ok_or_else(unsupported)?;
            put(&mut wire, path, json!(count));
        }
        for (name, value) in request.extra.iter() {
            put(&mut wire, name, value.clone());
        }
        for (name, value) in self.fixed {
            put(&mut wire, name, Value::String((*value).to_owned()));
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
