//! Google Programmable Search Engine (`GET /customsearch/v1`, reference gateway
//! `litellm/llms/google_pse/search/transformation.py`). The key rides the query string under the
//! spec's `auth.kind = "query"`, the engine id (`cx`) is a field of the call and the call must name
//! it: a call without one would be sent to the vendor to fail. One query is one flat billed unit, so
//! the result count is refused above the vendor's ten per page, never clamped, and several queries
//! are refused (the reference joins them into one request that would be billed once per query).

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, search};
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const ENGINE: &str = "cx";
const MAX_RESULTS: u32 = 10;
/// The fields of the vendor's request a call may carry besides the query, the count and the two
/// unified filters. `key`, `q` and `num` are not among them: the key is the deployment's, the query
/// and the count have their own fields.
const EXTRAS: &[&str] = &[
    ENGINE,
    "start",
    "cr",
    "dateRestrict",
    "exactTerms",
    "excludeTerms",
    "fileType",
    "filter",
    "gl",
    "hq",
    "imgSize",
    "imgType",
    "linkSite",
    "lr",
    "orTerms",
    "relatedSite",
    "rights",
    "safe",
    "searchType",
    "siteSearch",
    "siteSearchFilter",
    "sort",
];

pub(super) struct GooglePseSearch;

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn engine_named(extra: &Extra) -> bool {
    extra
        .get(ENGINE)
        .and_then(Value::as_str)
        .is_some_and(|engine| !engine.trim().is_empty())
}

impl ServiceImpl for GooglePseSearch {
    fn service(&self) -> SpecService {
        SpecService::Search
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        EXTRAS
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: search::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let search::Query::One(query) = request.query else {
            return Err(unsupported());
        };
        let single_domain = request
            .search_domain_filter
            .as_ref()
            .is_none_or(|domains| domains.len() == 1);
        let unsupported_field = request.max_tokens.is_some()
            || request.max_tokens_per_page.is_some()
            || request.search_recency_filter.is_some()
            || !single_domain
            || request
                .max_results
                .is_some_and(|count| count == 0 || count > MAX_RESULTS)
            || !engine_named(&request.extra)
            || request
                .extra
                .keys()
                .any(|name| !EXTRAS.contains(&name.as_str()))
            || (request.country.is_some() && request.extra.contains_key("gl"))
            || (request.search_domain_filter.is_some()
                && (request.extra.contains_key("siteSearch")
                    || request.extra.contains_key("siteSearchFilter")));
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::new();
        wire.insert("q".to_owned(), Value::String(query));
        if let Some(count) = request.max_results {
            wire.insert("num".to_owned(), json!(count));
        }
        if let Some([domain]) = request.search_domain_filter.as_deref() {
            wire.insert("siteSearch".to_owned(), Value::String(domain.clone()));
            wire.insert("siteSearchFilter".to_owned(), Value::String("i".to_owned()));
        }
        if let Some(country) = request.country {
            wire.insert("gl".to_owned(), Value::String(country.to_uppercase()));
        }
        for (name, value) in request.extra.iter() {
            wire.insert(name.clone(), value.clone());
        }
        Ok(Value::Object(wire))
    }

    /// `items` is absent from an answer without results; each item is read as the reference reads
    /// it, title, link and snippet, with the date fields the unified shape names left empty.
    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Value = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        if !wire.is_object() {
            return Err(malformed());
        }
        let items = match wire.get("items") {
            None => Some(Vec::new()),
            Some(Value::Array(items)) => items.iter().map(result_of).collect::<Option<Vec<_>>>(),
            Some(_) => None,
        }
        .ok_or_else(malformed)?;
        let canonical = search::Response {
            id: None,
            results: serde_json::value::to_raw_value(&items).map_err(|_| malformed())?,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn http_get(&self) -> bool {
        true
    }
}

fn text_of(item: &Value, field: &str) -> String {
    item.get(field)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

fn result_of(item: &Value) -> Option<Value> {
    item.is_object().then(|| {
        json!({
            "title": text_of(item, "title"),
            "url": text_of(item, "link"),
            "snippet": text_of(item, "snippet"),
            "date": null,
            "last_updated": null,
        })
    })
}
