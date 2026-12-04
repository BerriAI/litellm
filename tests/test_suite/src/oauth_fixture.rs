//! A minimal OAuth authorization server for the upstream OAuth tests (D2: a protocol peer, never
//! a provider business response). It serves RFC 8414 and RFC 9728 metadata and a `/token`
//! endpoint for `client_credentials`, and can be told to misbehave.

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::extract::{RawQuery, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::Timestamp;
use litellm_ports::oauth::{IdClaims, IdTokenVerifier, VerifyError};
use litellm_util::jws::{Jws, KeySet, SigningKey, sign_compact, unverified_payload};
use litellm_util::secret::SecretValue;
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
    pub token_error_extra: Map<String, Value>,
    pub require_client_auth: bool,
    pub metadata_overrides: Map<String, Value>,
    pub resource_overrides: Map<String, Value>,
    pub metadata_missing: bool,
    pub subject: String,
    pub email: Option<String>,
    pub email_verified: bool,
    pub issue_refresh_token: bool,
    pub single_use_refresh: bool,
    pub omit_id_token: bool,
    pub omit_authorize_iss: bool,
    pub authorize_iss: Option<String>,
    pub token_extra: Map<String, Value>,
    pub id_token_claims: Map<String, Value>,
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
            token_error_extra: Map::new(),
            require_client_auth: true,
            metadata_overrides: Map::new(),
            resource_overrides: Map::new(),
            metadata_missing: false,
            subject: "upstream-sub-1".to_owned(),
            email: Some("alice@example.com".to_owned()),
            email_verified: true,
            issue_refresh_token: true,
            single_use_refresh: false,
            omit_id_token: false,
            omit_authorize_iss: false,
            authorize_iss: None,
            token_extra: Map::new(),
            id_token_claims: Map::new(),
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

/// How the RFC 7591 registration endpoint answers: by default `201` with the configured client id
/// and the metadata echoed, plus a registration access token the caller must never keep.
#[derive(Debug, Clone)]
pub struct RegistrationBehavior {
    pub status: u16,
    pub reply: Option<Value>,
}

struct CodeGrant {
    challenge: String,
    redirect_uri: String,
    nonce: Option<String>,
    scope: Option<String>,
}

struct Shared {
    base: String,
    config: Mutex<FakeOAuthConfig>,
    requests: Mutex<Vec<RecordedTokenRequest>>,
    jtis: Mutex<HashSet<String>>,
    codes: Mutex<HashMap<String, CodeGrant>>,
    refresh_tokens: Mutex<HashSet<String>>,
    authorizations: Mutex<Vec<Vec<(String, String)>>>,
    registration: Mutex<RegistrationBehavior>,
    registrations: Mutex<Vec<Value>>,
    id_key: ed25519_dalek::SigningKey,
    metadata_hits: AtomicUsize,
    issued: AtomicUsize,
    refreshed: AtomicUsize,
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
            codes: Mutex::new(HashMap::new()),
            refresh_tokens: Mutex::new(HashSet::new()),
            authorizations: Mutex::new(Vec::new()),
            registration: Mutex::new(RegistrationBehavior {
                status: 201,
                reply: None,
            }),
            registrations: Mutex::new(Vec::new()),
            id_key: ed25519_dalek::SigningKey::from_bytes(&[5; 32]),
            metadata_hits: AtomicUsize::new(0),
            issued: AtomicUsize::new(0),
            refreshed: AtomicUsize::new(0),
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
            .route("/authorize", get(authorize))
            .route("/jwks", get(jwks))
            .route("/token", post(token))
            .route("/register", post(register))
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

    pub fn jwks(&self) -> String {
        jwks_document(&self.shared)
    }

    /// Changes how the registration endpoint answers.
    pub fn configure_registration(&self, change: impl FnOnce(&mut RegistrationBehavior)) {
        change(&mut locked(&self.shared.registration));
    }

    /// The metadata documents registrations carried, in order.
    pub fn registrations(&self) -> Vec<Value> {
        locked(&self.shared.registrations).clone()
    }

    pub fn authorizations(&self) -> Vec<Vec<(String, String)>> {
        locked(&self.shared.authorizations).clone()
    }

    pub fn revoke_refresh_tokens(&self) {
        locked(&self.shared.refresh_tokens).clear();
    }

    pub fn refresh_tokens_issued(&self) -> usize {
        self.shared.refreshed.load(Ordering::SeqCst)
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
const TOKEN_EXCHANGE_GRANT: &str = "urn:ietf:params:oauth:grant-type:token-exchange";
const JWT_BEARER_GRANT: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
const ID_JAG_TYPE: &str = "urn:ietf:params:oauth:token-type:id-jag";
const ID_JAG_PREFIX: &str = "idjag-";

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
        let mut body = Map::from_iter([("error".to_owned(), Value::from(error.clone()))]);
        body.extend(config.token_error_extra.clone());
        return json_response(StatusCode::BAD_REQUEST, &Value::Object(body));
    }
    let accepted = if !config.require_client_auth {
        true
    } else if config.client_jwks.is_some() {
        assertion_authenticated(&shared, &config, &form)
    } else {
        authenticated(&config, &headers, &form)
    };
    if !accepted {
        return error_response(StatusCode::UNAUTHORIZED, "invalid_client");
    }
    let field = |name: &str| {
        form.iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    };
    match field("grant_type") {
        Some("client_credentials") => issue(&shared, &config, "mcp.read", Extras::default()),
        Some("authorization_code") => authorization_code_grant(&shared, &config, &field),
        Some("refresh_token") => refresh_grant(&shared, &config, field("refresh_token")),
        Some(TOKEN_EXCHANGE_GRANT) => exchange_grant(&shared, &config, &field),
        Some(JWT_BEARER_GRANT) => jwt_bearer_grant(&shared, &config, &field),
        _ => error_response(StatusCode::BAD_REQUEST, "unsupported_grant_type"),
    }
}

async fn register(State(shared): State<Arc<Shared>>, body: Bytes) -> Response {
    let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    locked(&shared.registrations).push(request.clone());
    let behavior = locked(&shared.registration).clone();
    let status = StatusCode::from_u16(behavior.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    if let Some(reply) = behavior.reply {
        return json_response(status, &reply);
    }
    let config = locked(&shared.config).clone();
    let echoed = |name: &str| request.get(name).cloned().unwrap_or(Value::Null);
    json_response(
        status,
        &json!({
            "client_id": config.client_id,
            "client_id_issued_at": 1_700_000_000,
            "redirect_uris": echoed("redirect_uris"),
            "token_endpoint_auth_method": echoed("token_endpoint_auth_method"),
            "registration_access_token": "registration-access-secret",
            "registration_client_uri": format!("{}/register/1", shared.base),
        }),
    )
}

fn query_pairs(raw: Option<String>) -> Vec<(String, String)> {
    url::form_urlencoded::parse(raw.unwrap_or_default().as_bytes())
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect()
}

async fn authorize(State(shared): State<Arc<Shared>>, RawQuery(raw): RawQuery) -> Response {
    let params = query_pairs(raw);
    locked(&shared.authorizations).push(params.clone());
    let config = locked(&shared.config).clone();
    let param = |name: &str| {
        params
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    };
    let valid = param("response_type").as_deref() == Some("code")
        && param("client_id").as_deref() == Some(config.client_id.as_str())
        && param("code_challenge_method").as_deref() == Some("S256");
    let (Some(challenge), Some(redirect_uri), Some(state), true) = (
        param("code_challenge"),
        param("redirect_uri"),
        param("state"),
        valid,
    ) else {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request");
    };
    let mut raw_code = [0u8; 16];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut raw_code);
    let code = URL_SAFE_NO_PAD.encode(raw_code);
    locked(&shared.codes).insert(
        code.clone(),
        CodeGrant {
            challenge,
            redirect_uri,
            nonce: param("nonce"),
            scope: param("scope"),
        },
    );
    let mut answer = Map::from_iter([
        ("code".to_owned(), Value::from(code)),
        ("state".to_owned(), Value::from(state)),
    ]);
    if !config.omit_authorize_iss {
        let iss = config.authorize_iss.unwrap_or_else(|| shared.base.clone());
        answer.insert("iss".to_owned(), Value::from(iss));
    }
    json_response(StatusCode::OK, &Value::Object(answer))
}

fn jwks_document(shared: &Shared) -> String {
    json!({"keys": [{
        "kty": "OKP", "crv": "Ed25519", "kid": "fake-1",
        "x": URL_SAFE_NO_PAD.encode(shared.id_key.verifying_key().as_bytes()),
    }]})
    .to_string()
}

async fn jwks(State(shared): State<Arc<Shared>>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        jwks_document(&shared),
    )
        .into_response()
}

fn authorization_code_grant<'a>(
    shared: &Shared,
    config: &FakeOAuthConfig,
    field: &impl Fn(&str) -> Option<&'a str>,
) -> Response {
    let Some(grant) = field("code").and_then(|code| locked(&shared.codes).remove(code)) else {
        return error_response(StatusCode::BAD_REQUEST, "invalid_grant");
    };
    let verified = field("code_verifier").is_some_and(|verifier| {
        litellm_domain::oauth::pkce::verify_s256(verifier, &grant.challenge)
    });
    if !verified || field("redirect_uri") != Some(grant.redirect_uri.as_str()) {
        return error_response(StatusCode::BAD_REQUEST, "invalid_grant");
    }
    issue(
        shared,
        config,
        grant.scope.as_deref().unwrap_or("mcp.read"),
        Extras {
            nonce: grant.nonce.as_deref(),
            id_token: true,
            refresh: true,
        },
    )
}

fn refresh_grant(shared: &Shared, config: &FakeOAuthConfig, presented: Option<&str>) -> Response {
    let known = presented.is_some_and(|token| {
        let mut valid = locked(&shared.refresh_tokens);
        if config.single_use_refresh {
            valid.remove(token)
        } else {
            valid.contains(token)
        }
    });
    if !known {
        return error_response(StatusCode::BAD_REQUEST, "invalid_grant");
    }
    issue(
        shared,
        config,
        "mcp.read",
        Extras {
            refresh: true,
            ..Extras::default()
        },
    )
}

#[derive(Default)]
struct Extras<'a> {
    nonce: Option<&'a str>,
    id_token: bool,
    refresh: bool,
}

fn issue(shared: &Shared, config: &FakeOAuthConfig, scope: &str, extras: Extras<'_>) -> Response {
    let issued = shared.issued.fetch_add(1, Ordering::SeqCst) + 1;
    let access_token = config
        .access_token
        .clone()
        .unwrap_or_else(|| format!("fake-access-token-{issued}"));
    let mut body = Map::from_iter([
        ("access_token".to_owned(), Value::from(access_token)),
        (
            "token_type".to_owned(),
            Value::from(config.token_type.clone()),
        ),
        ("expires_in".to_owned(), config.expires_in.clone()),
        ("scope".to_owned(), Value::from(scope)),
    ]);
    if config.issue_refresh_token && extras.refresh {
        let sequence = shared.refreshed.fetch_add(1, Ordering::SeqCst) + 1;
        let refresh = format!("fake-refresh-token-{sequence}");
        locked(&shared.refresh_tokens).insert(refresh.clone());
        body.insert("refresh_token".to_owned(), Value::from(refresh));
    }
    if extras.id_token && !config.omit_id_token && scope.split(' ').any(|s| s == "openid") {
        body.insert(
            "id_token".to_owned(),
            Value::from(id_token(shared, config, extras.nonce)),
        );
    }
    body.extend(config.token_extra.clone());
    json_response(StatusCode::OK, &Value::Object(body))
}

fn id_token(shared: &Shared, config: &FakeOAuthConfig, nonce: Option<&str>) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0));
    let mut claims = Map::from_iter([
        ("iss".to_owned(), Value::from(shared.base.clone())),
        ("sub".to_owned(), Value::from(config.subject.clone())),
        ("aud".to_owned(), Value::from(config.client_id.clone())),
        ("iat".to_owned(), Value::from(now)),
        ("exp".to_owned(), Value::from(now + 3600)),
        (
            "email_verified".to_owned(),
            Value::from(config.email_verified),
        ),
    ]);
    if let Some(email) = &config.email {
        claims.insert("email".to_owned(), Value::from(email.clone()));
    }
    if let Some(nonce) = nonce {
        claims.insert("nonce".to_owned(), Value::from(nonce));
    }
    claims.extend(config.id_token_claims.clone());
    sign_compact(
        &SigningKey::Ed25519(shared.id_key.clone()),
        Some("fake-1"),
        &claims,
    )
    .unwrap_or_default()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyCall {
    pub issuer: String,
    pub jwks_url: Url,
    pub audiences: Vec<String>,
    pub nonce: Option<String>,
}

/// The `IdTokenVerifier` port over a fixed key set, for tests of its consumers: it checks the
/// signature through `util::jws`, then issuer, audience, expiry and nonce, and records its calls.
#[derive(Clone)]
pub struct FakeIdTokenVerifier {
    keys: Arc<KeySet>,
    calls: Arc<Mutex<Vec<VerifyCall>>>,
}

impl FakeIdTokenVerifier {
    pub fn new(jwks: &str) -> Result<FakeIdTokenVerifier, SupportError> {
        let keys = KeySet::parse(jwks.as_bytes())
            .ok_or_else(|| SupportError::Fixture("jwks does not parse".to_owned()))?;
        Ok(FakeIdTokenVerifier {
            keys: Arc::new(keys),
            calls: Arc::new(Mutex::new(Vec::new())),
        })
    }

    pub fn calls(&self) -> Vec<VerifyCall> {
        locked(&self.calls).clone()
    }
}

impl IdTokenVerifier for FakeIdTokenVerifier {
    async fn verify(
        &self,
        token: &SecretValue,
        issuer: &str,
        jwks_url: &Url,
        audiences: &[String],
        nonce: Option<&str>,
        now: Timestamp,
    ) -> Result<IdClaims, VerifyError> {
        locked(&self.calls).push(VerifyCall {
            issuer: issuer.to_owned(),
            jwks_url: jwks_url.clone(),
            audiences: audiences.to_vec(),
            nonce: nonce.map(str::to_owned),
        });
        let jws = Jws::parse(token.expose()).map_err(|_| VerifyError::Malformed)?;
        jws.verify(&self.keys)
            .map_err(|_| VerifyError::BadSignature)?;
        let mut claims = jws.claims;
        let text = |claims: &Map<String, Value>, name: &str| {
            claims.get(name).and_then(Value::as_str).map(str::to_owned)
        };
        if text(&claims, "iss").as_deref() != Some(issuer) {
            return Err(VerifyError::WrongIssuer);
        }
        let audience: Vec<String> = match claims.get("aud") {
            Some(Value::String(one)) => vec![one.clone()],
            Some(Value::Array(many)) => many
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
            _ => Vec::new(),
        };
        if !audience.iter().any(|aud| audiences.contains(aud)) {
            return Err(VerifyError::WrongAudience);
        }
        let exp = claims
            .get("exp")
            .and_then(Value::as_i64)
            .and_then(|seconds| Timestamp::from_second(seconds).ok())
            .ok_or(VerifyError::Malformed)?;
        if exp <= now {
            return Err(VerifyError::Expired);
        }
        let presented = text(&claims, "nonce");
        if nonce.is_some() && presented.as_deref() != nonce {
            return Err(VerifyError::NonceMismatch);
        }
        let email_verified = claims.get("email_verified").and_then(Value::as_bool);
        for name in ["iss", "aud", "exp", "iat", "nonce", "email_verified"] {
            claims.remove(name);
        }
        Ok(IdClaims {
            issuer: issuer.to_owned(),
            subject: text(&claims, "sub").ok_or(VerifyError::Malformed)?,
            email: text(&claims, "email"),
            email_verified,
            audience,
            nonce: presented,
            exp,
            extra: claims,
        })
    }
}

fn exchange_grant<'a>(
    shared: &Shared,
    config: &FakeOAuthConfig,
    field: &impl Fn(&str) -> Option<&'a str>,
) -> Response {
    if field("subject_token").is_none_or(str::is_empty) {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request");
    }
    if field("requested_token_type") != Some(ID_JAG_TYPE) {
        return issue(shared, config, "mcp.read", Extras::default());
    }
    let issued = shared.issued.fetch_add(1, Ordering::SeqCst) + 1;
    let mut body = Map::from_iter([
        (
            "access_token".to_owned(),
            Value::from(format!("{ID_JAG_PREFIX}{issued}")),
        ),
        ("issued_token_type".to_owned(), Value::from(ID_JAG_TYPE)),
        ("token_type".to_owned(), Value::from("N_A")),
        ("expires_in".to_owned(), Value::from(300)),
    ]);
    body.extend(config.token_extra.clone());
    json_response(StatusCode::OK, &Value::Object(body))
}

fn jwt_bearer_grant<'a>(
    shared: &Shared,
    config: &FakeOAuthConfig,
    field: &impl Fn(&str) -> Option<&'a str>,
) -> Response {
    let on_behalf_of = field("requested_token_use") == Some("on_behalf_of");
    let id_jag = field("assertion").is_some_and(|assertion| assertion.starts_with(ID_JAG_PREFIX));
    if !on_behalf_of && !id_jag {
        return error_response(StatusCode::BAD_REQUEST, "invalid_grant");
    }
    issue(shared, config, "mcp.read", Extras::default())
}
