//! The Qdrant semantic store (design §8.5, plan Task 36) over its REST API. All namespaces share
//! one collection; a point carries its namespace (`ns`, team and digest), its expiry instant
//! (`exp`, epoch milliseconds) and its sealed payload (`p`, base64), and every search is
//! filtered to one namespace and to live points, so a point of another team is never a
//! candidate. The collection is created on first use with cosine distance and the dimension of
//! the first vector.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::CONTENT_TYPE;
use http::{HeaderName, HeaderValue, Method, Request};
use litellm_domain::ids::TeamId;
use litellm_ports::clock::Clock;
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_ports::semantic_cache::{
    EntryId, Hit, Namespace, SemanticEntry, SemanticError, SemanticStore,
};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio::sync::OnceCell;
use url::Url;

const API_KEY: HeaderName = HeaderName::from_static("api-key");
const JSON: &str = "application/json";

/// Where the collection lives: the server (an origin, no path), the collection name and the API
/// key, when the server asks for one.
#[derive(Clone)]
pub struct QdrantConfig {
    pub endpoint: Url,
    pub collection: String,
    pub api_key: Option<SecretValue>,
}

impl std::fmt::Debug for QdrantConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QdrantConfig")
            .field("collection", &self.collection)
            .finish_non_exhaustive()
    }
}

/// [`SemanticStore`] on Qdrant.
pub struct QdrantSemanticStore {
    cfg: QdrantConfig,
    egress: Arc<dyn Egress>,
    clock: Arc<dyn Clock>,
    ready: OnceCell<()>,
}

impl std::fmt::Debug for QdrantSemanticStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QdrantSemanticStore")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl QdrantSemanticStore {
    pub fn new(
        cfg: QdrantConfig,
        egress: Arc<dyn Egress>,
        clock: Arc<dyn Clock>,
    ) -> QdrantSemanticStore {
        QdrantSemanticStore {
            cfg,
            egress,
            clock,
            ready: OnceCell::new(),
        }
    }

    fn now_ms(&self) -> i64 {
        self.clock.now().as_millisecond()
    }

    fn url(&self, path: &str) -> String {
        format!(
            "{}/collections/{}{path}",
            self.cfg.endpoint.as_str().trim_end_matches('/'),
            self.cfg.collection
        )
    }

    async fn call(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<EgressResponse, SemanticError> {
        let mut builder = Request::builder()
            .method(method)
            .uri(self.url(path))
            .header(CONTENT_TYPE, JSON);
        if let Some(key) = &self.cfg.api_key {
            let mut value = HeaderValue::from_str(key.expose())
                .map_err(|_| SemanticError::Backend("the api key is not a header value".into()))?;
            value.set_sensitive(true);
            builder = builder.header(API_KEY, value);
        }
        let body = match body {
            Some(body) => Bytes::from(
                serde_json::to_vec(body)
                    .map_err(|_| SemanticError::Backend("the request does not encode".into()))?,
            ),
            None => Bytes::new(),
        };
        let request = builder
            .body(body)
            .map_err(|_| SemanticError::Backend("the request is not valid".into()))?;
        self.egress.send(request).await.map_err(egress_error)
    }

    /// A 2xx answer parsed as JSON; any other status is an error of its class.
    async fn ok_json(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value, SemanticError> {
        let answer = self.call(method, path, body).await?;
        check(&answer)?;
        serde_json::from_slice(&answer.body)
            .map_err(|_| SemanticError::Backend("the answer is not JSON".into()))
    }

    /// The collection exists with a payload index on the two filtered fields.
    async fn ensure_collection(&self, dimensions: usize) -> Result<(), SemanticError> {
        self.ready
            .get_or_try_init(|| async {
                let found = self.call(Method::GET, "", None).await?;
                if found.status == 404 {
                    let create = json!({"vectors": {"size": dimensions, "distance": "Cosine"}});
                    self.ok_json(Method::PUT, "", Some(&create)).await?;
                } else {
                    check(&found)?;
                }
                for (field, schema) in [("ns", "keyword"), ("team", "keyword"), ("exp", "integer")]
                {
                    let index = json!({"field_name": field, "field_schema": schema});
                    self.ok_json(Method::PUT, "/index?wait=true", Some(&index))
                        .await?;
                }
                Ok(())
            })
            .await
            .map(drop)
    }

    async fn store(&self, ns: &Namespace, entry: SemanticEntry) -> Result<(), SemanticError> {
        if entry.vector.is_empty() || entry.vector.iter().any(|v| !v.is_finite()) {
            return Err(SemanticError::Backend("the vector is not usable".into()));
        }
        self.ensure_collection(entry.vector.len()).await?;
        let now = self.now_ms();
        let expired = json!({"filter": {"must": [{"key": "exp", "range": {"lte": now}}]}});
        if let Err(error) = self
            .ok_json(Method::POST, "/points/delete?wait=false", Some(&expired))
            .await
        {
            tracing::warn!(%error, "expired semantic cache points not removed");
        }
        let expires = now.saturating_add(i64::from(entry.ttl.get()).saturating_mul(1000));
        let point = json!({"points": [{
            "id": entry.id.uuid_string(),
            "vector": entry.vector,
            "payload": {
                "ns": namespace(ns),
                "team": ns.team.to_string(),
                "exp": expires,
                "p": STANDARD.encode(&entry.payload),
            },
        }]});
        self.ok_json(Method::PUT, "/points?wait=true", Some(&point))
            .await
            .map(drop)
    }

    async fn nearest(
        &self,
        ns: &Namespace,
        query: &[f32],
        k: usize,
        min_score: f32,
    ) -> Result<Vec<Hit>, SemanticError> {
        if k == 0 || query.is_empty() {
            return Ok(Vec::new());
        }
        let search = json!({
            "vector": query,
            "limit": k,
            "score_threshold": min_score,
            "with_payload": {"include": ["p"]},
            "filter": {"must": [
                {"key": "ns", "match": {"value": namespace(ns)}},
                {"key": "exp", "range": {"gt": self.now_ms()}},
            ]},
        });
        let answer = self
            .call(Method::POST, "/points/search", Some(&search))
            .await?;
        if answer.status == 404 {
            return Ok(Vec::new());
        }
        check(&answer)?;
        let body: Value = serde_json::from_slice(&answer.body)
            .map_err(|_| SemanticError::Backend("the answer is not JSON".into()))?;
        let points = body
            .get("result")
            .and_then(Value::as_array)
            .ok_or_else(|| SemanticError::Backend("the answer has no result".into()))?;
        Ok(points.iter().filter_map(hit_of).collect())
    }
}

impl SemanticStore for QdrantSemanticStore {
    fn search<'a>(
        &'a self,
        ns: &'a Namespace,
        query: &'a [f32],
        k: usize,
        min_score: f32,
    ) -> BoxFuture<'a, Result<Vec<Hit>, SemanticError>> {
        Box::pin(self.nearest(ns, query, k, min_score))
    }

    fn put<'a>(
        &'a self,
        ns: &'a Namespace,
        entry: SemanticEntry,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(self.store(ns, entry))
    }

    fn delete<'a>(
        &'a self,
        ns: &'a Namespace,
        id: EntryId,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(async move {
            let by_id = json!({"filter": {"must": [
                {"key": "ns", "match": {"value": namespace(ns)}},
                {"has_id": [id.uuid_string()]},
            ]}});
            let answer = self
                .call(Method::POST, "/points/delete?wait=true", Some(&by_id))
                .await?;
            if answer.status == 404 {
                return Ok(());
            }
            check(&answer)
        })
    }

    fn flush_team<'a>(&'a self, team: TeamId) -> BoxFuture<'a, Result<u64, SemanticError>> {
        Box::pin(async move {
            let filter = json!({"must": [
                {"key": "team", "match": {"value": team.to_string()}},
            ]});
            let counted = self
                .call(
                    Method::POST,
                    "/points/count",
                    Some(&json!({"filter": filter, "exact": true})),
                )
                .await?;
            if counted.status == 404 {
                return Ok(0);
            }
            check(&counted)?;
            let body: Value = serde_json::from_slice(&counted.body)
                .map_err(|_| SemanticError::Backend("the answer is not JSON".into()))?;
            let count = body
                .pointer("/result/count")
                .and_then(Value::as_u64)
                .ok_or_else(|| SemanticError::Backend("the answer has no count".into()))?;
            self.ok_json(
                Method::POST,
                "/points/delete?wait=true",
                Some(&json!({"filter": filter})),
            )
            .await?;
            Ok(count)
        })
    }
}

/// The value of the `ns` payload field: team and digest.
fn namespace(ns: &Namespace) -> String {
    format!("{}.{}", ns.team, ns.digest_hex())
}

fn hit_of(point: &Value) -> Option<Hit> {
    let id = parse_id(point.get("id")?.as_str()?)?;
    let score = point.get("score")?.as_f64()? as f32;
    let payload = STANDARD
        .decode(point.pointer("/payload/p")?.as_str()?)
        .ok()?;
    Some(Hit {
        id,
        score,
        payload: Bytes::from(payload),
    })
}

fn parse_id(text: &str) -> Option<EntryId> {
    let bytes = hex::decode(text.replace('-', "")).ok()?;
    Some(EntryId(<[u8; 16]>::try_from(bytes.as_slice()).ok()?))
}

fn egress_error(error: EgressError) -> SemanticError {
    match error {
        EgressError::Connect | EgressError::Timeout | EgressError::Tls => {
            SemanticError::Unavailable
        }
        EgressError::Policy => SemanticError::Backend("the endpoint is refused by policy".into()),
        EgressError::TooLarge => SemanticError::Backend("the answer is too large".into()),
    }
}

/// Success is a 2xx status; a busy or failing server is unavailable, anything else is rejected.
fn check(answer: &EgressResponse) -> Result<(), SemanticError> {
    match answer.status {
        200..=299 => Ok(()),
        429 | 500..=599 => Err(SemanticError::Unavailable),
        status => Err(SemanticError::Backend(format!(
            "qdrant answered status {status}"
        ))),
    }
}
