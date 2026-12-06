//! DuckDuckGo Instant Answer (`GET https://api.duckduckgo.com/?q=..&format=json`, reference gateway
//! `litellm/llms/duckduckgo/search/transformation.py`). The API takes no key and is free; it answers
//! with an abstract and related topics, not ranked web results. The answer is mapped as the
//! reference maps it: the abstract first, then every related topic (a topic group is flattened),
//! with the topic text split into title and snippet. The vendor has no count parameter and the
//! reference truncates on the client: a request with `max_results` is refused here instead.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, search};
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

/// The vendor's own switches, each 0 or 1.
const SWITCHES: [&str; 4] = ["pretty", "no_redirect", "no_html", "skip_disambig"];
const TITLE_CHARS: usize = 50;
const TITLE_SPLIT: &str = " - ";

pub(super) struct DuckDuckGoSearch;

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn is_switch(value: &Value) -> bool {
    matches!(value.as_u64(), Some(0 | 1))
}

impl ServiceImpl for DuckDuckGoSearch {
    fn service(&self) -> SpecService {
        SpecService::Search
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &SWITCHES
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: search::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let search::Query::One(query) = request.query else {
            return Err(unsupported());
        };
        let unsupported_field = request.max_results.is_some()
            || request.max_tokens.is_some()
            || request.max_tokens_per_page.is_some()
            || request.country.is_some()
            || request.search_domain_filter.is_some()
            || request.search_recency_filter.is_some()
            || request
                .extra
                .iter()
                .any(|(name, value)| !SWITCHES.contains(&name.as_str()) || !is_switch(value));
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::new();
        wire.insert("q".to_owned(), Value::String(query));
        wire.insert("format".to_owned(), Value::String("json".to_owned()));
        for (name, value) in request.extra.iter() {
            wire.insert(name.clone(), value.clone());
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Value = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        if !wire.is_object() {
            return Err(malformed());
        }
        let mut results = Vec::new();
        if let (Some(url), Some(text)) = (
            non_empty(&wire, "AbstractURL"),
            non_empty(&wire, "AbstractText"),
        ) {
            results.push(result(
                wire.get("Heading")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                url,
                text,
            ));
        }
        let topics = match wire.get("RelatedTopics") {
            None => &[][..],
            Some(Value::Array(topics)) => topics.as_slice(),
            Some(_) => return Err(malformed()),
        };
        for topic in topics {
            if let Some(found) = topic_result(topic) {
                results.push(found);
            } else if let Some(Value::Array(group)) = topic.get("Topics") {
                results.extend(group.iter().filter_map(topic_result));
            }
        }
        let canonical = search::Response {
            id: None,
            results: serde_json::value::to_raw_value(&results).map_err(|_| malformed())?,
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

fn non_empty(value: &Value, field: &str) -> Option<String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

fn result(title: String, url: String, snippet: String) -> Value {
    json!({
        "title": title,
        "url": url,
        "snippet": snippet,
        "date": null,
        "last_updated": null,
    })
}

/// A topic with a link and a text: split at the first " - " into title and snippet, else the title
/// is the text cut to its first fifty characters and the snippet is all of it.
fn topic_result(topic: &Value) -> Option<Value> {
    let url = topic.get("FirstURL")?.as_str()?;
    let text = topic.get("Text")?.as_str()?;
    let (title, snippet) = match text.split_once(TITLE_SPLIT) {
        Some((title, snippet)) => (title.to_owned(), snippet.to_owned()),
        None if text.chars().count() > TITLE_CHARS => {
            let head: String = text.chars().take(TITLE_CHARS).collect();
            (format!("{head}..."), text.to_owned())
        }
        None => (text.to_owned(), text.to_owned()),
    };
    Some(result(title, url.to_owned(), snippet))
}
