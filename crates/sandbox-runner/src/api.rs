//! The runner's HTTP API (design §8.10.13). Every route except `/healthz` needs the verified
//! mTLS peer (set by the acceptor) and a valid request token whose claims match the request.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Extension;
use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::stdio::{EnvItem, Isolation, SpecContext, validate_spec};
use litellm_domain::sandbox::egress::EgressPolicy;
use litellm_domain::sandbox::quota::QuotaExceeded;
use litellm_domain::sandbox::token::{RequestClaims, instance_key_digest};
use litellm_domain::sandbox::wire::{EnsureBody, EnsureReply, InstanceReply, WireKey};
use litellm_ports::sandbox::Purpose;
use litellm_util::envelope::{EnvelopeKey, open};
use litellm_util::jws::KeySet;
use serde::Serialize;

use crate::backend::docker::check_image;
use crate::backend::{BackendError, ResolvedSpec};
use crate::bridge::{BridgeError, BridgeReply};
use crate::code_exec::CodeExecRuntime;
use crate::harness::session::HarnessSessions;
use crate::lifecycle::{EnsureError, InstanceManager};
use crate::token::{JtiCache, RequestToken, TokenError};

const ENSURE_BODY_LIMIT: usize = 1024 * 1024;
pub(crate) const ENVELOPE_REPLAY_SECS: i64 = 3600;
const SESSION_HEADER: &str = "mcp-session-id";

#[derive(Debug, Clone)]
pub struct PeerIdentity;

pub struct RunnerState {
    pub keys: KeySet,
    pub jti: JtiCache,
    pub envelope_key: EnvelopeKey,
    pub envelope_replay: JtiCache,
    pub manager: Arc<InstanceManager>,
    pub allowed_commands: Vec<String>,
    pub allowed_registries: Vec<String>,
    pub max_resources: litellm_domain::mcp::stdio::Resources,
    pub max_frame: usize,
    pub harness: Option<Arc<HarnessSessions>>,
    pub code_exec: Option<Arc<CodeExecRuntime>>,
}

#[derive(Debug)]
pub enum ApiError {
    Unauthorized(&'static str),
    Forbidden(&'static str),
    BadRequest(&'static str),
    NotFound,
    Quota(QuotaExceeded),
    Unavailable(&'static str),
    Gateway(&'static str),
    Conflict(&'static str),
    Unprocessable(&'static str),
    TooLarge,
    Timeout,
}

#[derive(Serialize)]
struct ErrorBody {
    error: &'static str,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, code, retry) = match self {
            ApiError::Unauthorized(code) => (StatusCode::UNAUTHORIZED, code, None),
            ApiError::Forbidden(code) => (StatusCode::FORBIDDEN, code, None),
            ApiError::BadRequest(code) => (StatusCode::BAD_REQUEST, code, None),
            ApiError::NotFound => (StatusCode::NOT_FOUND, "not_found", None),
            ApiError::Quota(q) => (
                StatusCode::TOO_MANY_REQUESTS,
                "quota_exceeded",
                Some(q.retry_after.as_secs().max(1)),
            ),
            ApiError::Unavailable(code) => (StatusCode::SERVICE_UNAVAILABLE, code, None),
            ApiError::Gateway(code) => (StatusCode::BAD_GATEWAY, code, None),
            ApiError::Conflict(code) => (StatusCode::CONFLICT, code, None),
            ApiError::Unprocessable(code) => (StatusCode::UNPROCESSABLE_ENTITY, code, None),
            ApiError::TooLarge => (StatusCode::PAYLOAD_TOO_LARGE, "frame_too_large", None),
            ApiError::Timeout => (StatusCode::GATEWAY_TIMEOUT, "upstream_timeout", None),
        };
        let mut response = json_response(status, &ErrorBody { error: code });
        if let Some(secs) = retry
            && let Ok(value) = HeaderValue::from_str(&secs.to_string())
        {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        response
    }
}

pub(crate) fn now_secs() -> i64 {
    jiff::Timestamp::now().as_second()
}

impl RunnerState {
    pub(crate) fn authorize(&self, headers: &HeaderMap) -> Result<RequestClaims, ApiError> {
        let token = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .ok_or(ApiError::Unauthorized("token_missing"))?;
        RequestToken::verify(&self.keys, token, now_secs(), &self.jti).map_err(|e| match e {
            TokenError::Replayed => ApiError::Unauthorized("token_replayed"),
            TokenError::Expired => ApiError::Unauthorized("token_expired"),
            TokenError::TooLong => ApiError::Unauthorized("token_lifetime"),
            TokenError::Audience => ApiError::Unauthorized("token_audience"),
            TokenError::CacheFull => ApiError::Unavailable("replay_cache_full"),
            TokenError::Malformed | TokenError::Signature => {
                ApiError::Unauthorized("token_invalid")
            }
        })
    }

    async fn instance_claims(
        &self,
        headers: &HeaderMap,
        id: InstanceId,
    ) -> Result<RequestClaims, ApiError> {
        let claims = self.authorize(headers)?;
        let row = self
            .manager
            .registry()
            .get(id)
            .await
            .map_err(|_| ApiError::Unavailable("registry_unavailable"))?
            .ok_or(ApiError::NotFound)?;
        let matches = claims.instance_key == instance_key_digest(&row.key)
            && row.org == Some(claims.org)
            && claims.server_id == row.key.server;
        if matches {
            Ok(claims)
        } else {
            Err(ApiError::Forbidden("claims_mismatch"))
        }
    }
}

fn parse_id(raw: &str) -> Result<InstanceId, ApiError> {
    raw.parse().map_err(|_| ApiError::NotFound)
}

fn ensure_failure(e: EnsureError) -> ApiError {
    match e {
        EnsureError::Quota(q) => ApiError::Quota(q),
        EnsureError::Backend(BackendError::Unsupported(_)) => {
            ApiError::BadRequest("unsupported_spec")
        }
        EnsureError::Backend(_) => ApiError::Gateway("instance_start_failed"),
        EnsureError::Registry(_) => ApiError::Unavailable("registry_unavailable"),
        EnsureError::HeldElsewhere | EnsureError::NotReady => {
            ApiError::Unavailable("instance_not_ready")
        }
    }
}

fn isolation_matches(isolation: Isolation, isolation_key: &str) -> bool {
    match isolation {
        Isolation::Shared => isolation_key == "shared",
        Isolation::PerUser => isolation_key.starts_with("user:"),
        Isolation::PerSession => isolation_key.starts_with("session:"),
    }
}

fn sealed_names(env: &[EnvItem]) -> BTreeSet<String> {
    env.iter()
        .filter_map(|item| match item {
            EnvItem::Literal { .. } => None,
            EnvItem::CredentialRef { name, .. }
            | EnvItem::Variable { name, .. }
            | EnvItem::RequestHeader { name, .. } => Some(name.clone()),
        })
        .collect()
}

async fn ensure(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let claims = state.authorize(&headers)?;
    let body: EnsureBody =
        serde_json::from_slice(&body).map_err(|_| ApiError::BadRequest("body_invalid"))?;
    let key = body
        .key
        .into_key()
        .map_err(|_| ApiError::BadRequest("key_invalid"))?;
    let digest = instance_key_digest(&key);
    let claims_match = claims.server_id == key.server
        && claims.spec_version == key.spec_version
        && claims.instance_key == digest
        && claims.org == body.org
        && claims.purpose == body.purpose;
    if !claims_match {
        return Err(ApiError::Forbidden("claims_mismatch"));
    }
    let purpose = Purpose::parse(&body.purpose).ok_or(ApiError::BadRequest("purpose_invalid"))?;
    if !matches!(
        purpose,
        Purpose::ToolCall | Purpose::CatalogScan | Purpose::HealthProbe
    ) {
        return Err(ApiError::BadRequest("purpose_unsupported"));
    }
    let (spec, variables) = body
        .spec
        .into_spec()
        .map_err(|_| ApiError::BadRequest("spec_invalid"))?;
    let ctx = SpecContext {
        allowed_commands: state.allowed_commands.clone(),
        declared_variables: variables,
        max_resources: state.max_resources,
    };
    validate_spec(&spec, &ctx).map_err(|_| ApiError::BadRequest("spec_invalid"))?;
    if spec.version != key.spec_version || !isolation_matches(spec.isolation, &key.isolation_key) {
        return Err(ApiError::BadRequest("spec_invalid"));
    }
    if let litellm_domain::mcp::stdio::Runtime::Image { reference } = &spec.runtime {
        check_image(reference, &state.allowed_registries)
            .map_err(|_| ApiError::BadRequest("image_registry_not_allowed"))?;
    }
    let sealed = STANDARD
        .decode(&body.secrets)
        .map_err(|_| ApiError::BadRequest("envelope_invalid"))?;
    let opened = open(&state.envelope_key, digest.as_bytes(), &sealed)
        .map_err(|_| ApiError::BadRequest("envelope_rejected"))?;
    let now = now_secs();
    state
        .envelope_replay
        .insert_once(&hex_of(&opened.nonce), now, now + ENVELOPE_REPLAY_SECS)
        .map_err(|_| ApiError::BadRequest("envelope_replayed"))?;
    let provided: BTreeSet<String> = opened.entries.iter().map(|(n, _)| n.clone()).collect();
    if provided.len() != opened.entries.len() || provided != sealed_names(&spec.env) {
        return Err(ApiError::BadRequest("envelope_names_mismatch"));
    }
    let literals = spec.env.iter().filter_map(|item| match item {
        EnvItem::Literal { name, value } => Some((
            name.clone(),
            litellm_util::secret::SecretValue::new(value.clone()),
        )),
        _ => None,
    });
    let env: Vec<_> = literals.chain(opened.entries).collect();
    let resolved = ResolvedSpec {
        egress: EgressPolicy::new(&spec.egress, &[]),
        spec,
    };
    let id = state
        .manager
        .ensure(&key, body.org, resolved, env)
        .await
        .map_err(ensure_failure)?;
    Ok(json_response(
        StatusCode::OK,
        &EnsureReply {
            instance_id: id,
            bridge_path: format!("/v1/instances/{id}/mcp"),
        },
    ))
}

pub(crate) fn hex_of(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

async fn remove_instance(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path(raw): Path<String>,
) -> Result<Response, ApiError> {
    let id = parse_id(&raw)?;
    state.instance_claims(&headers, id).await?;
    match state.manager.remove(id).await {
        Ok(true) => Ok(StatusCode::NO_CONTENT.into_response()),
        Ok(false) => Err(ApiError::NotFound),
        Err(e) => Err(ensure_failure(e)),
    }
}

async fn list_instances(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let claims = state.authorize(&headers)?;
    let rows = state
        .manager
        .registry()
        .list(Some(claims.org))
        .await
        .map_err(|_| ApiError::Unavailable("registry_unavailable"))?;
    let replies: Vec<InstanceReply> = rows
        .into_iter()
        .filter_map(|row| {
            Some(InstanceReply {
                instance_id: row.id,
                key: WireKey::from_key(&row.key),
                org: row.org?,
                state: row.state.name().to_owned(),
            })
        })
        .collect();
    Ok(json_response(StatusCode::OK, &replies))
}

fn bridge_failure(e: BridgeError) -> ApiError {
    match e {
        BridgeError::BadMessage | BridgeError::DuplicateId => {
            ApiError::BadRequest("message_invalid")
        }
        BridgeError::TooLarge => ApiError::TooLarge,
        BridgeError::SessionExists => ApiError::Conflict("session_exists"),
        BridgeError::UnknownSession => ApiError::NotFound,
        BridgeError::ProcessGone => ApiError::Gateway("process_gone"),
        BridgeError::Timeout => ApiError::Timeout,
    }
}

fn session_of(headers: &HeaderMap) -> Option<&str> {
    headers.get(SESSION_HEADER).and_then(|v| v.to_str().ok())
}

async fn bridge_post(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path(raw): Path<String>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let id = parse_id(&raw)?;
    state.instance_claims(&headers, id).await?;
    let live = state.manager.live(id).ok_or(ApiError::NotFound)?;
    live.touch();
    let reply = live
        .bridge
        .post(session_of(&headers), &body)
        .await
        .map_err(bridge_failure)?;
    match reply {
        BridgeReply::Accepted => Ok(StatusCode::ACCEPTED.into_response()),
        BridgeReply::Json { session, body } => {
            let mut response = Response::new(Body::from(body));
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            if let Some(session) = session
                && let Ok(value) = HeaderValue::from_str(&session)
            {
                response.headers_mut().insert(SESSION_HEADER, value);
            }
            Ok(response)
        }
    }
}

async fn bridge_delete(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path(raw): Path<String>,
) -> Result<Response, ApiError> {
    let id = parse_id(&raw)?;
    state.instance_claims(&headers, id).await?;
    let live = state.manager.live(id).ok_or(ApiError::NotFound)?;
    if !live.bridge.session_matches(session_of(&headers)) {
        return Err(ApiError::NotFound);
    }
    state.manager.recycle(id, "session_ended").await;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn healthz() -> StatusCode {
    StatusCode::OK
}

pub fn router(state: Arc<RunnerState>) -> Router {
    let limit = state.max_frame.max(ENSURE_BODY_LIMIT) + 1024;
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/instances:ensure", post(ensure))
        .route("/v1/instances", get(list_instances))
        .route("/v1/instances/{id}", delete(remove_instance))
        .route(
            "/v1/instances/{id}/mcp",
            post(bridge_post).delete(bridge_delete),
        )
        .merge(crate::harness::api::routes())
        .merge(crate::code_exec::routes())
        .layer(DefaultBodyLimit::max(limit))
        .with_state(state)
}

pub(crate) fn json_response<T: Serialize>(status: StatusCode, value: &T) -> Response {
    let body = serde_json::to_vec(value).unwrap_or_default();
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}
