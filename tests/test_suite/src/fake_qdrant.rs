//! A local Qdrant REST server for the semantic store tests: collections, payload indexes, point
//! upsert, filtered cosine search with a score threshold, and delete by filter. It implements
//! only the calls the store makes, with the filter conditions it uses (`match`, `range`,
//! `has_id`), and records every request.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::response::Response;
use litellm_domain::platform::similarity::cosine;
use serde_json::{Value, json};
use url::Url;

use crate::SupportError;

pub const API_KEY: &str = "qdrant-test-key";

#[derive(Debug, Clone)]
pub struct Received {
    pub method: Method,
    pub path: String,
    pub headers: HeaderMap,
    pub body: Value,
}

#[derive(Clone)]
struct Point {
    vector: Vec<f32>,
    payload: Value,
}

#[derive(Default)]
struct Collection {
    dimensions: usize,
    points: BTreeMap<String, Point>,
}

struct Shared {
    require_key: bool,
    collections: Mutex<BTreeMap<String, Collection>>,
    received: Mutex<Vec<Received>>,
    status: Mutex<Option<u16>>,
}

pub struct FakeQdrant {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeQdrant {
    /// A server that requires the `api-key` header when `require_key`.
    pub async fn start(require_key: bool) -> Result<Self, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            require_key,
            collections: Mutex::new(BTreeMap::new()),
            received: Mutex::new(Vec::new()),
            status: Mutex::new(None),
        });
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("fake qdrant stopped: {err}");
            }
        });
        Ok(Self { addr, shared, task })
    }

    pub fn endpoint(&self) -> Url {
        Url::parse(&format!("http://{}/", self.addr)).unwrap_or_else(|_| {
            Url::parse("http://127.0.0.1/").unwrap_or_else(|_| unreachable_url())
        })
    }

    pub fn answer_status(&self, status: Option<u16>) {
        *self
            .shared
            .status
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = status;
    }

    pub fn received(&self) -> Vec<Received> {
        self.shared
            .received
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The payloads of every point of `collection`, as stored.
    pub fn payloads(&self, collection: &str) -> Vec<Value> {
        self.shared
            .collections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(collection)
            .map(|c| c.points.values().map(|p| p.payload.clone()).collect())
            .unwrap_or_default()
    }

    pub fn dimensions(&self, collection: &str) -> Option<usize> {
        self.shared
            .collections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(collection)
            .map(|c| c.dimensions)
    }
}

impl Drop for FakeQdrant {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn unreachable_url() -> Url {
    Url::parse("http://127.0.0.1/").unwrap_or_else(|_| unreachable_url())
}

fn reply(status: u16, body: &Value) -> Response {
    let mut response = Response::new(Body::from(body.to_string()));
    *response.status_mut() =
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    response.headers_mut().insert(
        "content-type",
        axum::http::HeaderValue::from_static("application/json"),
    );
    response
}

/// Whether `point` satisfies every `must` condition of `filter`.
fn matches(filter: &Value, id: &str, point: &Point) -> bool {
    let Some(must) = filter.get("must").and_then(Value::as_array) else {
        return true;
    };
    must.iter().all(|condition| {
        if let Some(ids) = condition.get("has_id").and_then(Value::as_array) {
            return ids.iter().any(|candidate| candidate.as_str() == Some(id));
        }
        let Some(key) = condition.get("key").and_then(Value::as_str) else {
            return false;
        };
        let value = point.payload.get(key);
        if let Some(expected) = condition.pointer("/match/value") {
            return value == Some(expected);
        }
        let Some(range) = condition.get("range") else {
            return false;
        };
        let Some(actual) = value.and_then(Value::as_i64) else {
            return false;
        };
        let bound = |name: &str| range.get(name).and_then(Value::as_i64);
        bound("gt").is_none_or(|b| actual > b)
            && bound("gte").is_none_or(|b| actual >= b)
            && bound("lt").is_none_or(|b| actual < b)
            && bound("lte").is_none_or(|b| actual <= b)
    })
}

fn vector_of(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_f64())
                .map(|v| v as f32)
                .collect()
        })
        .unwrap_or_default()
}

async fn handle(State(shared): State<Arc<Shared>>, request: Request<Body>) -> Response {
    let (parts, body) = request.into_parts();
    let bytes = axum::body::to_bytes(body, 8 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let path = parts.uri.path().to_owned();
    shared
        .received
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Received {
            method: parts.method.clone(),
            path: path.clone(),
            headers: parts.headers.clone(),
            body: body.clone(),
        });
    if shared.require_key
        && parts.headers.get("api-key").and_then(|v| v.to_str().ok()) != Some(API_KEY)
    {
        return reply(401, &json!({"status": {"error": "unauthorized"}}));
    }
    let forced = *shared.status.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(code) = forced {
        return reply(code, &json!({"status": {"error": "forced"}}));
    }
    let segments: Vec<&str> = path.trim_matches('/').split('/').collect();
    let ["collections", name, rest @ ..] = segments.as_slice() else {
        return reply(404, &json!({}));
    };
    let mut collections = shared
        .collections
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    match (&parts.method, rest) {
        (&Method::GET, []) => match collections.get(*name) {
            Some(_) => reply(200, &json!({"result": {"status": "green"}})),
            None => reply(404, &json!({"status": {"error": "not found"}})),
        },
        (&Method::PUT, []) => {
            let dimensions = body
                .pointer("/vectors/size")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            collections.insert(
                (*name).to_owned(),
                Collection {
                    dimensions,
                    points: BTreeMap::new(),
                },
            );
            reply(200, &json!({"result": true}))
        }
        (&Method::PUT, ["index"]) => reply(200, &json!({"result": {"status": "completed"}})),
        (method, rest) => {
            let Some(collection) = collections.get_mut(*name) else {
                return reply(404, &json!({"status": {"error": "not found"}}));
            };
            match (method, rest) {
                (&Method::PUT, ["points"]) => {
                    for point in body
                        .get("points")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        let vector = vector_of(point.get("vector").unwrap_or(&Value::Null));
                        if vector.len() != collection.dimensions {
                            return reply(400, &json!({"status": {"error": "wrong vector size"}}));
                        }
                        let id = point
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let payload = point.get("payload").cloned().unwrap_or(Value::Null);
                        collection.points.insert(id, Point { vector, payload });
                    }
                    reply(200, &json!({"result": {"status": "completed"}}))
                }
                (&Method::POST, ["points", "count"]) => {
                    let filter = body.get("filter").cloned().unwrap_or(Value::Null);
                    let count = collection
                        .points
                        .iter()
                        .filter(|(id, point)| matches(&filter, id, point))
                        .count();
                    reply(200, &json!({"result": {"count": count}}))
                }
                (&Method::POST, ["points", "delete"]) => {
                    let filter = body.get("filter").cloned().unwrap_or(Value::Null);
                    collection
                        .points
                        .retain(|id, point| !matches(&filter, id, point));
                    reply(200, &json!({"result": {"status": "completed"}}))
                }
                (&Method::POST, ["points", "search"]) => {
                    let query = vector_of(body.get("vector").unwrap_or(&Value::Null));
                    if query.len() != collection.dimensions {
                        return reply(400, &json!({"status": {"error": "wrong vector size"}}));
                    }
                    let filter = body.get("filter").cloned().unwrap_or(Value::Null);
                    let limit = body.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
                    let threshold = body
                        .get("score_threshold")
                        .and_then(Value::as_f64)
                        .unwrap_or(f64::MIN);
                    let mut found: Vec<(String, f32, Value)> = collection
                        .points
                        .iter()
                        .filter(|(id, point)| matches(&filter, id, point))
                        .filter_map(|(id, point)| {
                            let score = cosine(&query, &point.vector)?;
                            (f64::from(score) >= threshold).then(|| {
                                let p = point.payload.get("p").cloned().unwrap_or(Value::Null);
                                (id.clone(), score, json!({"p": p}))
                            })
                        })
                        .collect();
                    found.sort_by(|a, b| b.1.total_cmp(&a.1));
                    found.truncate(limit);
                    let result: Vec<Value> = found
                        .into_iter()
                        .map(|(id, score, payload)| json!({"id": id, "score": score, "payload": payload}))
                        .collect();
                    reply(200, &json!({"result": result}))
                }
                _ => reply(404, &json!({})),
            }
        }
    }
}
