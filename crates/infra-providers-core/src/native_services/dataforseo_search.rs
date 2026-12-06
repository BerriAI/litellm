use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, search};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

pub(super) struct DataforseoSearch;

const DEPTH_CAP: u32 = 10;
const OK: i64 = 20000;
const DEFAULT_LANGUAGE: &str = "en";
const DEFAULT_LOCATION: u64 = 2250;

#[derive(Deserialize)]
struct Wire {
    status_code: Option<i64>,
    tasks: Vec<Task>,
}

#[derive(Deserialize)]
struct Task {
    status_code: i64,
    result: Option<Vec<ResultSet>>,
}

#[derive(Deserialize)]
struct ResultSet {
    items: Option<Vec<Value>>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn failed(code: i64) -> UpstreamError {
    UpstreamError {
        provider_code: Some(code.to_string()),
        ..malformed()
    }
}

fn text(extra: &Extra, name: &str) -> Result<Option<Value>, UpstreamError> {
    match extra.get(name) {
        None => Ok(None),
        Some(value @ Value::String(_)) => Ok(Some(value.clone())),
        Some(_) => Err(unsupported()),
    }
}

impl ServiceImpl for DataforseoSearch {
    fn service(&self) -> SpecService {
        SpecService::Search
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &["language_code", "location_code", "device", "os"]
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: search::Request =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.max_tokens.is_some()
            || request.max_tokens_per_page.is_some()
            || request.country.is_some()
            || request.search_domain_filter.is_some()
            || request.search_recency_filter.is_some()
            || request.max_results.is_some_and(|count| count > DEPTH_CAP)
            || request.extra.keys().any(|name| {
                !["language_code", "location_code", "device", "os"].contains(&name.as_str())
            });
        let search::Query::One(keyword) = request.query else {
            return Err(unsupported());
        };
        if unsupported_field {
            return Err(unsupported());
        }
        let mut task = Map::from_iter([("keyword".to_owned(), Value::String(keyword))]);
        if let Some(depth) = request.max_results {
            task.insert("depth".to_owned(), json!(depth));
        }
        let language = text(&request.extra, "language_code")?
            .unwrap_or_else(|| Value::String(DEFAULT_LANGUAGE.to_owned()));
        let location = match request.extra.get("location_code") {
            None => json!(DEFAULT_LOCATION),
            Some(code) if code.is_u64() => code.clone(),
            Some(_) => return Err(unsupported()),
        };
        task.insert("language_code".to_owned(), language);
        task.insert("location_code".to_owned(), location);
        for name in ["device", "os"] {
            if let Some(value) = text(&request.extra, name)? {
                task.insert(name.to_owned(), value);
            }
        }
        Ok(Value::Array(vec![Value::Object(task)]))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        if let Some(code) = wire.status_code.filter(|code| *code != OK) {
            return Err(failed(code));
        }
        let [task] = <[Task; 1]>::try_from(wire.tasks).map_err(|_| malformed())?;
        if task.status_code != OK {
            return Err(failed(task.status_code));
        }
        let sets = task.result.ok_or_else(malformed)?;
        let organic: Vec<Value> = sets
            .into_iter()
            .flat_map(|set| set.items.unwrap_or_default())
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("organic"))
            .collect();
        let canonical = search::Response {
            id: None,
            results: serde_json::value::to_raw_value(&organic).map_err(|_| malformed())?,
            extra: Extra::new(),
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
