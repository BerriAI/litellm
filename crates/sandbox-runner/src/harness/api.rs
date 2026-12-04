//! The harness routes of the runner (design §8.23.6). Every route needs the verified mTLS peer
//! and a request token whose claims name this very session with purpose `harness`; the session
//! belongs to the organization in the token, anything else is a 404.

use std::convert::Infallible;
use std::sync::Arc;

use axum::Extension;
use axum::Router;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::sandbox::harness_wire::{
    CALLBACK_TOKEN_ENTRY, HarnessApprovalBody, HarnessCreateBody, HarnessTurnBody, PURPOSE_HARNESS,
    session_instance_key,
};
use litellm_domain::sandbox::token::{RequestClaims, instance_key_digest};
use litellm_util::envelope::open;
use ulid::Ulid;

use super::HarnessError;
use super::events::Decision;
use super::session::HarnessSessions;
use crate::api::{
    ApiError, ENVELOPE_REPLAY_SECS, PeerIdentity, RunnerState, hex_of, json_response, now_secs,
};

fn harness_failure(error: HarnessError) -> ApiError {
    match error {
        HarnessError::Invalid(code) => ApiError::BadRequest(code),
        HarnessError::InstallFailed(_) => ApiError::Unprocessable("harness_install_failed"),
        HarnessError::NotFound => ApiError::NotFound,
        HarnessError::Forbidden => ApiError::Forbidden("session_org_mismatch"),
        HarnessError::StateLost => ApiError::Conflict("session_state_lost"),
        HarnessError::TurnRunning => ApiError::Conflict("turn_in_progress"),
        HarnessError::Ended => ApiError::Conflict("session_ended"),
        HarnessError::Capacity => ApiError::Unavailable("harness_capacity"),
        HarnessError::EgressUnenforced => ApiError::BadRequest("egress_unenforced"),
        HarnessError::CallbackNotAllowed => ApiError::BadRequest("callback_not_allowed"),
        HarnessError::PathRejected => ApiError::BadRequest("path_rejected"),
        HarnessError::TooLarge => ApiError::TooLarge,
        HarnessError::Io(_) => ApiError::Unavailable("harness_io"),
    }
}

fn sessions_of(state: &RunnerState) -> Result<&Arc<HarnessSessions>, ApiError> {
    state
        .harness
        .as_ref()
        .ok_or(ApiError::BadRequest("purpose_unsupported"))
}

fn parse_session(raw: &str) -> Result<Ulid, ApiError> {
    raw.parse().map_err(|_| ApiError::NotFound)
}

fn session_claims(
    state: &RunnerState,
    headers: &HeaderMap,
    id: Ulid,
) -> Result<RequestClaims, ApiError> {
    let claims = state.authorize(headers)?;
    let key = session_instance_key(id);
    let matches = claims.purpose == PURPOSE_HARNESS
        && claims.server_id == key.server
        && claims.spec_version == key.spec_version
        && claims.instance_key == instance_key_digest(&key);
    if matches {
        Ok(claims)
    } else {
        Err(ApiError::Forbidden("claims_mismatch"))
    }
}

async fn create(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let sessions = sessions_of(&state)?;
    let body: HarnessCreateBody =
        serde_json::from_slice(&body).map_err(|_| ApiError::BadRequest("body_invalid"))?;
    let id = body
        .session_id
        .parse::<Ulid>()
        .map_err(|_| ApiError::BadRequest("session_id"))?;
    let claims = session_claims(&state, &headers, id)?;
    if claims.org != body.org {
        return Err(ApiError::Forbidden("claims_mismatch"));
    }
    let digest = claims.instance_key.clone();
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
    let mut entries = opened.entries;
    let token = match (entries.pop(), entries.is_empty()) {
        (Some((name, value)), true) if name == CALLBACK_TOKEN_ENTRY => value,
        _ => return Err(ApiError::BadRequest("envelope_names_mismatch")),
    };
    let reply = sessions
        .create(&body, token)
        .await
        .map_err(harness_failure)?;
    Ok(json_response(StatusCode::OK, &reply))
}

async fn fetch(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path(raw): Path<String>,
) -> Result<Response, ApiError> {
    let sessions = sessions_of(&state)?;
    let id = parse_session(&raw)?;
    let claims = session_claims(&state, &headers, id)?;
    let reply = sessions.get(claims.org, id).map_err(harness_failure)?;
    Ok(json_response(StatusCode::OK, &reply))
}

async fn remove(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path(raw): Path<String>,
) -> Result<Response, ApiError> {
    let sessions = sessions_of(&state)?;
    let id = parse_session(&raw)?;
    let claims = session_claims(&state, &headers, id)?;
    sessions
        .delete(claims.org, id)
        .await
        .map_err(harness_failure)?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn turn(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path(raw): Path<String>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let sessions = sessions_of(&state)?;
    let id = parse_session(&raw)?;
    let claims = session_claims(&state, &headers, id)?;
    let body: HarnessTurnBody =
        serde_json::from_slice(&body).map_err(|_| ApiError::BadRequest("body_invalid"))?;
    let stream = sessions
        .start_turn(claims.org, id, &body)
        .await
        .map_err(harness_failure)?;
    let lines = stream.into_stream().map(|event| {
        let mut line = serde_json::to_vec(&event).unwrap_or_default();
        line.push(b'\n');
        Ok::<Bytes, Infallible>(Bytes::from(line))
    });
    let mut response = Response::new(Body::from_stream(lines));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    Ok(response)
}

async fn approve(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path((raw, approval_id)): Path<(String, String)>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let sessions = sessions_of(&state)?;
    let id = parse_session(&raw)?;
    let claims = session_claims(&state, &headers, id)?;
    let body: HarnessApprovalBody =
        serde_json::from_slice(&body).map_err(|_| ApiError::BadRequest("body_invalid"))?;
    let reason = body.reason.unwrap_or_else(|| {
        if body.allow {
            "approved".to_owned()
        } else {
            "denied by the caller".to_owned()
        }
    });
    let delivered = sessions
        .answer(
            claims.org,
            id,
            &approval_id,
            Decision {
                allow: body.allow,
                reason,
            },
        )
        .map_err(harness_failure)?;
    if delivered {
        Ok(StatusCode::NO_CONTENT.into_response())
    } else {
        Err(ApiError::NotFound)
    }
}

async fn interrupt(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path(raw): Path<String>,
) -> Result<Response, ApiError> {
    let sessions = sessions_of(&state)?;
    let id = parse_session(&raw)?;
    let claims = session_claims(&state, &headers, id)?;
    sessions
        .interrupt(claims.org, id)
        .map_err(harness_failure)?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn read_file(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    Path((raw, relative)): Path<(String, String)>,
) -> Result<Response, ApiError> {
    let sessions = sessions_of(&state)?;
    let id = parse_session(&raw)?;
    let claims = session_claims(&state, &headers, id)?;
    let data = sessions
        .read_file(claims.org, id, &relative)
        .await
        .map_err(harness_failure)?;
    let mut response = Response::new(Body::from(data));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    Ok(response)
}

pub fn routes() -> Router<Arc<RunnerState>> {
    Router::new()
        .route("/v1/harness/sessions", post(create))
        .route("/v1/harness/sessions/{id}", get(fetch).delete(remove))
        .route("/v1/harness/sessions/{id}/turns", post(turn))
        .route(
            "/v1/harness/sessions/{id}/approvals/{approval_id}",
            post(approve),
        )
        .route("/v1/harness/sessions/{id}/interrupt", post(interrupt))
        .route("/v1/harness/sessions/{id}/files/{*path}", get(read_file))
}
