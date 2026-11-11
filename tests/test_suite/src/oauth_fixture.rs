//! A minimal OAuth authorization server for the upstream OAuth tests (D2: a protocol peer, never
//! a provider business response). It serves RFC 8414 and RFC 9728 metadata and a `/token`
//! endpoint for `client_credentials`, and can be told to misbehave.

use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_util::jws::{Jws, KeySet, unverified_payload};
use serde_json::{Map, Value, json};
use url::Url;

use crate::SupportError;

#[derive(Debug, Clone)]
pub struct FakeOAuthConfig {
    pub client_id: String,
    pub client_secret: Option<String>,
    pub client_jwks: Option<String>,
    pub expires_in: Value,
    pub token_type: String,
    pub access_token: Option<String>,
    pub token_delay: Duration,
    pub token_error: Option<String>,
    pub metadata_overrides: Map<String, Value>,
    pub resource_overrides: Map<String, Value>,
    pub metadata_missing: bool,
}

impl Default for FakeOAuthConfig {
    fn default() -> FakeOAuthConfig {
        FakeOAuthConfig {
            client_id: "gateway-client".to_owned(),
            client_secret: Some("s3cret/with+specials".to_owned()),
            client_jwks: None,
            expires_in: json!(3600),
            token_type: "Bearer".to_owned(),
            access_token: None,
            token_delay: Duration::ZERO,
            token_error: None,
            metadata_overrides: Map::new(),
            resource_overrides: Map::new(),
            metadata_missing: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedTokenRequest {
    pub authorization: Option<String>,
    pub form: Vec<(String, String)>,
}

impl RecordedTokenRequest {
    pub fn field(&self, name: &str) -> Option<&str> {
        self.form
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

struct Shared {
    base: String,
    config: Mutex<FakeOAuthConfig>,
    requests: Mutex<Vec<RecordedTokenRequest>>,
    jtis: Mutex<HashSet<String>>,
    metadata_hits: AtomicUsize,
    issued: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
}

fn json_response(status: StatusCode, body: &Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

fn parse(text: &str) -> Result<Url, SupportError> {
    Url::parse(text).map_err(|e| SupportError::Fixture(e.to_string()))
}

fn locked<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub struct FakeOAuthServer {
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeOAuthServer {
    pub async fn start(config: FakeOAuthConfig) -> Result<FakeOAuthServer, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            base: format!("http://{addr}"),
            config: Mutex::new(config),
            requests: Mutex::new(Vec::new()),
            jtis: Mutex::new(HashSet::new()),
            metadata_hits: AtomicUsize::new(0),
            issued: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
        });
        let router = Router::new()
            .route("/.well-known/oauth-authorization-server", get(as_metadata))
            .route(
                "/.well-known/oauth-authorization-server/{*rest}",
                get(as_metadata),
            )
            .route("/.well-known/openid-configuration", get(as_metadata))
            .route(
                "/.well-known/oauth-protected-resource",
                get(resource_metadata),
            )
            .route(
                "/.well-known/oauth-protected-resource/{*rest}",
                get(resource_metadata),
            )
            .route("/token", post(token))
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, router).await {
                eprintln!("fake oauth server stopped: {err}");
            }
        });
        Ok(FakeOAuthServer { shared, task })
    }

    pub fn base(&self) -> Result<Url, SupportError> {
        parse(&self.shared.base)
    }

    pub fn issuer(&self) -> String {
        self.shared.base.clone()
    }

    pub fn token_url(&self) -> Result<Url, SupportError> {
        parse(&format!("{}/token", self.shared.base))
    }

    pub fn configure(&self, change: impl FnOnce(&mut FakeOAuthConfig)) {
        change(&mut locked(&self.shared.config));
    }

    pub fn requests(&self) -> Vec<RecordedTokenRequest> {
        locked(&self.shared.requests).clone()
    }

    pub fn token_requests(&self) -> usize {
        locked(&self.shared.requests).len()
    }

    pub fn metadata_requests(&self) -> usize {
        self.shared.metadata_hits.load(Ordering::SeqCst)
    }

    pub fn max_concurrent_token_requests(&self) -> usize {
        self.shared.max_in_flight.load(Ordering::SeqCst)
    }
}

impl Drop for FakeOAuthServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn document(overrides: &Map<String, Value>, honest: Value) -> Response {
    let mut doc = honest.as_object().cloned().unwrap_or_default();
    doc.extend(overrides.clone());
    json_response(StatusCode::OK, &Value::Object(doc))
}

async fn as_metadata(State(shared): State<Arc<Shared>>) -> Response {
    shared.metadata_hits.fetch_add(1, Ordering::SeqCst);
    let config = locked(&shared.config).clone();
    if config.metadata_missing {
        return StatusCode::NOT_FOUND.into_response();
    }
    let base = shared.base.clone();
    document(
        &config.metadata_overrides,
        json!({
            "issuer": base,
            "token_endpoint": format!("{base}/token"),
            "authorization_endpoint": format!("{base}/authorize"),
            "registration_endpoint": format!("{base}/register"),
            "jwks_uri": format!("{base}/jwks"),
            "token_endpoint_auth_methods_supported": ["client_secret_basic", "client_secret_post", "none"],
            "code_challenge_methods_supported": ["S256"],
        }),
    )
}

async fn resource_metadata(State(shared): State<Arc<Shared>>) -> Response {
    shared.metadata_hits.fetch_add(1, Ordering::SeqCst);
    let config = locked(&shared.config).clone();
    let base = shared.base.clone();
    document(
        &config.resource_overrides,
        json!({"resource": base, "authorization_servers": [base]}),
    )
}

fn error_response(status: StatusCode, error: &str) -> Response {
    json_response(status, &json!({"error": error}))
}

fn presented_basic(headers: &HeaderMap) -> Option<(String, String)> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let decoded = STANDARD.decode(value.strip_prefix("Basic ")?).ok()?;
    let text = String::from_utf8(decoded).ok()?;
    let (id, secret) = text.split_once(':')?;
    let decode = |part: &str| {
        url::form_urlencoded::parse(part.as_bytes())
            .next()
            .map(|(key, _)| key.into_owned())
    };
    Some((decode(id)?, decode(secret)?))
}

fn authenticated(config: &FakeOAuthConfig, headers: &HeaderMap, form: &[(String, String)]) -> bool {
    let field = |name: &str| {
        form.iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    };
    let (id, secret) = match presented_basic(headers) {
        Some((id, secret)) => (Some(id), Some(secret)),
        None => (field("client_id"), field("client_secret")),
    };
    id.as_deref() == Some(config.client_id.as_str()) && secret == config.client_secret
}

const ASSERTION_TYPE: &str = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer";

fn assertion_authenticated(
    shared: &Shared,
    config: &FakeOAuthConfig,
    form: &[(String, String)],
) -> bool {
    let field = |name: &str| {
        form.iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    };
    let (Some(jwks), Some(token)) = (&config.client_jwks, field("client_assertion")) else {
        return false;
    };
    let signed = field("client_assertion_type") == Some(ASSERTION_TYPE)
        && KeySet::parse(jwks.as_bytes())
            .zip(Jws::parse(token).ok())
            .is_some_and(|(keys, jws)| jws.verify(&keys).is_ok());
    let Some(claims) = unverified_payload(token).filter(|_| signed) else {
        return false;
    };
    let text = |name: &str| claims.get(name).and_then(Value::as_str);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0));
    let audience = format!("{}/token", shared.base);
    let current = claims
        .get("exp")
        .and_then(Value::as_i64)
        .is_some_and(|exp| exp > now);
    text("iss") == Some(config.client_id.as_str())
        && text("sub") == Some(config.client_id.as_str())
        && text("aud") == Some(audience.as_str())
        && current
        && text("jti").is_some_and(|jti| locked(&shared.jtis).insert(jti.to_owned()))
}

async fn token(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Bytes) -> Response {
    let form: Vec<(String, String)> = url::form_urlencoded::parse(&body)
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect();
    locked(&shared.requests).push(RecordedTokenRequest {
        authorization: headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned),
        form: form.clone(),
    });
    let now = shared.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    shared.max_in_flight.fetch_max(now, Ordering::SeqCst);
    let config = locked(&shared.config).clone();
    tokio::time::sleep(config.token_delay).await;
    shared.in_flight.fetch_sub(1, Ordering::SeqCst);
    if let Some(error) = &config.token_error {
        return error_response(StatusCode::BAD_REQUEST, error);
    }
    let accepted = if config.client_jwks.is_some() {
        assertion_authenticated(&shared, &config, &form)
    } else {
        authenticated(&config, &headers, &form)
    };
    if !accepted {
        return error_response(StatusCode::UNAUTHORIZED, "invalid_client");
    }
    let grant = form
        .iter()
        .find(|(key, _)| key == "grant_type")
        .map(|(_, value)| value.as_str());
    if grant != Some("client_credentials") {
        return error_response(StatusCode::BAD_REQUEST, "unsupported_grant_type");
    }
    let issued = shared.issued.fetch_add(1, Ordering::SeqCst) + 1;
    let access_token = config
        .access_token
        .clone()
        .unwrap_or_else(|| format!("fake-access-token-{issued}"));
    json_response(
        StatusCode::OK,
        &json!({
            "access_token": access_token,
            "token_type": config.token_type,
            "expires_in": config.expires_in,
            "scope": "mcp.read",
        }),
    )
}
