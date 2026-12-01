//! The management routes of integrations under `/admin/v1` (design §8.22.6, §8.11.9): the
//! destinations and their operations, the exports, the logging policies and the plugin
//! consents.
//!
//! The edge only authenticates, reads the body under a fixed limit and renders. Which rows a
//! caller may see and change is decided by `litellm-app` from the stored rows. A refusal is a
//! fixed code and message, the only caller text it can carry is the caller's own field path.

use std::future::Future;
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::request::Parts;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use http::{HeaderValue, StatusCode, header};
use jiff::Timestamp;
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::integrations::{
    Actor, AdminError, AdminStore, Consent, CursorState, DLQ_PAGE_MAX, ExportCursor, ExportRun,
    IntegrationAdmin, IntegrationPatch, IntegrationRecord, IntegrationStatus, KindInfo,
    NewIntegration, PolicyRef, ScopeRef, TestVerdict,
};
use litellm_domain::ids::{ApiKeyId, CredentialId, IntegrationId, OrgId, TeamId};
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::integrations::consent::ConsentTarget;
use litellm_domain::integrations::policy::{ContentMode, LoggingPolicy};
use litellm_domain::resilience::BreakerState;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};
use ulid::Ulid;

use crate::admin::{data_page_reply, data_reply, shape};
use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;

/// The largest accepted request body.
pub const MAX_BODY_BYTES: usize = 1_048_576;
const PREFIX: &str = "/admin/v1";

/// What the routes need besides the use cases.
pub struct IntegrationsApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub admin: Arc<IntegrationAdmin<S>>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

/// Everything a handler works with once the caller is authenticated.
struct Call<S> {
    admin: Arc<IntegrationAdmin<S>>,
    actor: Actor,
    parts: Parts,
    body: Body,
}

/// A response that ends a request early.
struct Fault(Box<Response>);

impl Fault {
    fn new(response: Response) -> Fault {
        Fault(Box::new(response))
    }
}

impl From<AdminError> for Fault {
    fn from(error: AdminError) -> Self {
        Fault::new(admin_error(&error))
    }
}

type Reply = Result<Response, Fault>;

fn error_body(status: StatusCode, code: &str, message: &str, field: Option<&str>) -> Response {
    let mut error = json!({ "code": code, "message": message });
    if let (Some(field), Some(map)) = (field, error.as_object_mut()) {
        map.insert("field".to_owned(), Value::String(field.to_owned()));
    }
    json_response(status, &json!({ "error": error }))
}

fn bad_request() -> Fault {
    Fault::new(error_body(
        StatusCode::BAD_REQUEST,
        "invalid_request",
        "the request is malformed",
        None,
    ))
}

fn not_found() -> Fault {
    Fault::new(admin_error(&AdminError::NotFound))
}

fn admin_error(error: &AdminError) -> Response {
    match error {
        AdminError::NotFound => error_body(
            StatusCode::NOT_FOUND,
            "not_found",
            "the resource does not exist",
            None,
        ),
        AdminError::Forbidden => error_body(
            StatusCode::FORBIDDEN,
            "forbidden",
            "the caller may not do this",
            None,
        ),
        AdminError::LicenseRequired(feature) => fail(
            &AppError::Auth(AuthError::LicenseRequired { feature: *feature }),
            ErrorProtocol::OpenAi,
        ),
        AdminError::Invalid { field, reason } => error_body(
            StatusCode::UNPROCESSABLE_ENTITY,
            reason.code(),
            reason.message(),
            Some(field),
        ),
        AdminError::Conflict(reason) => {
            error_body(StatusCode::CONFLICT, reason.code(), reason.message(), None)
        }
        AdminError::VersionRequired => error_body(
            StatusCode::PRECONDITION_REQUIRED,
            "version_required",
            "send the version in If-Match",
            None,
        ),
        AdminError::VersionMismatch => error_body(
            StatusCode::PRECONDITION_FAILED,
            "version_mismatch",
            "the version in If-Match is not the current one",
            None,
        ),
        AdminError::IdempotencyMismatch => error_body(
            StatusCode::UNPROCESSABLE_ENTITY,
            "idempotency_key_mismatch",
            "the idempotency key was used with a different request",
            None,
        ),
        AdminError::DestinationRejected => error_body(
            StatusCode::BAD_GATEWAY,
            "destination_rejected",
            "the destination did not take the event",
            None,
        ),
        AdminError::Unavailable => error_body(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
            "the service is unavailable",
            None,
        ),
    }
}

async fn run<A, S, F, Fut>(
    api: &IntegrationsApi<A, S>,
    req: Request,
    route: &'static str,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    F: FnOnce(Call<S>) -> Fut,
    Fut: Future<Output = Reply>,
{
    let (parts, body) = req.into_parts();
    let actor = match authenticate(api, &parts, route).await {
        Ok(actor) => actor,
        Err(response) => return *response,
    };
    let call = Call {
        admin: Arc::clone(&api.admin),
        actor,
        parts,
        body,
    };
    match work(call).await {
        Ok(response) => response,
        Err(Fault(response)) => *response,
    }
}

async fn authenticate<A, S>(
    api: &IntegrationsApi<A, S>,
    parts: &Parts,
    route: &str,
) -> Result<Actor, Box<Response>>
where
    A: ApiAuthentication + 'static,
{
    let refused = |error: AppError| Box::new(fail(&error, ErrorProtocol::OpenAi));
    let creds = credentials(&parts.headers).map_err(|e| refused(e.into()))?;
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or_else(|| refused(AppError::Internal("the peer address is not available")))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        route,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    api.auth
        .authenticate_admin(creds.as_ref(), &ctx)
        .await
        .map_err(|e| refused(e.into()))
}

async fn read_json<T: serde::de::DeserializeOwned>(body: Body) -> Result<T, Fault> {
    let bytes = to_bytes(body, MAX_BODY_BYTES).await.map_err(|_| {
        Fault::new(error_body(
            StatusCode::PAYLOAD_TOO_LARGE,
            "body_too_large",
            "the request body is too large",
            None,
        ))
    })?;
    serde_json::from_slice(&bytes).map_err(|_| bad_request())
}

fn parse_id<T: FromStr>(raw: &str) -> Result<T, Fault> {
    raw.parse().map_err(|_| not_found())
}

fn parse_ulid(raw: &str) -> Result<Ulid, Fault> {
    Ulid::from_string(raw).map_err(|_| not_found())
}

fn header_text<'a>(parts: &'a Parts, name: &str) -> Option<&'a str> {
    parts.headers.get(name).and_then(|v| v.to_str().ok())
}

fn if_match(parts: &Parts) -> Result<Option<u64>, Fault> {
    let Some(raw) = header_text(parts, "if-match") else {
        return Ok(None);
    };
    raw.trim()
        .trim_start_matches("W/")
        .trim_matches('"')
        .parse()
        .map(Some)
        .map_err(|_| bad_request())
}

struct ListQuery {
    limit: Option<u32>,
    cursor: Option<String>,
}

impl ListQuery {
    fn parse(parts: &Parts) -> Result<ListQuery, Fault> {
        let mut query = ListQuery {
            limit: None,
            cursor: None,
        };
        let pairs = parts
            .uri
            .query()
            .unwrap_or_default()
            .split('&')
            .filter(|pair| !pair.is_empty());
        for pair in pairs {
            let (name, value) = pair.split_once('=').ok_or_else(bad_request)?;
            let plain = value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
            if !plain {
                return Err(bad_request());
            }
            match name {
                "limit" => query.limit = Some(value.parse().map_err(|_| bad_request())?),
                "cursor" => query.cursor = Some(value.to_owned()),
                _ => return Err(bad_request()),
            }
        }
        Ok(query)
    }
}

fn timestamp(at: Timestamp) -> String {
    at.to_string()
}

fn scope_view(scope: &IntegrationScope) -> IntegrationScopeView {
    let view = |kind: &str, org: Option<String>, team: Option<String>, key: Option<String>| {
        IntegrationScopeView {
            kind: kind.to_owned(),
            org_id: org,
            team_id: team,
            key_id: key,
        }
    };
    match scope {
        IntegrationScope::Global => view("global", None, None, None),
        IntegrationScope::Org(org) => view("org", Some(org.to_string()), None, None),
        IntegrationScope::Team { org, team } => {
            view("team", Some(org.to_string()), Some(team.to_string()), None)
        }
        IntegrationScope::Key { org, team, key } => view(
            "key",
            Some(org.to_string()),
            Some(team.to_string()),
            Some(key.to_string()),
        ),
    }
}

fn record_json(rec: &IntegrationRecord) -> Value {
    shape(&IntegrationView {
        id: rec.id.to_string(),
        kind: rec.kind.id().to_owned(),
        scope: scope_view(&rec.scope),
        name: rec.name.clone(),
        enabled: rec.enabled,
        config: rec.config.clone(),
        credential_id: rec.credential_id.map(|c| c.to_string()),
        event_kinds: rec
            .event_kinds
            .iter()
            .map(|k| k.as_str().to_owned())
            .collect(),
        suppress_inherited: rec.suppress_inherited,
        content: shape(&rec.content),
        version: rec.version,
        created_by: shape(&rec.created_by),
    })
}

fn record_response(status: StatusCode, rec: &IntegrationRecord) -> Response {
    let mut response = json_response(status, &record_json(rec));
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{}\"", rec.version)) {
        response.headers_mut().insert(header::ETAG, etag);
    }
    response
}

fn state_name(state: CursorState) -> &'static str {
    match state {
        CursorState::Active => "active",
        CursorState::Stalled => "stalled",
        CursorState::Misconfigured => "misconfigured",
        CursorState::DeferredUnlicensed => "deferred_unlicensed",
    }
}

fn breaker_name(state: BreakerState) -> &'static str {
    match state {
        BreakerState::Closed => "closed",
        BreakerState::Open => "open",
        BreakerState::HalfOpen => "half_open",
    }
}

fn status_json(status: &IntegrationStatus) -> Value {
    shape(&IntegrationStatusView {
        enabled: status.enabled,
        state: state_name(status.state).to_owned(),
        cursor_seq: status.cursor_seq,
        watermark: status.watermark,
        lag: status.watermark.saturating_sub(status.cursor_seq),
        consecutive_failures: status.consecutive_failures,
        breaker: breaker_name(status.breaker).to_owned(),
        next_attempt_at: timestamp(status.next_attempt_at),
        last_error: status.last_error.clone(),
        dlq_depth: status.dlq_depth,
        gaps: status.gaps,
    })
}

fn kind_json(info: &KindInfo) -> Value {
    shape(&IntegrationKindView {
        id: info.id.to_owned(),
        aliases: info
            .aliases
            .iter()
            .map(|alias| (*alias).to_owned())
            .collect(),
        family: info.family.to_owned(),
        delivery: info.delivery.to_owned(),
        license_feature: info.feature.map(str::to_owned),
        schema: info.schema.clone(),
    })
}

fn export_json(run: &ExportRun) -> Value {
    shape(&ExportRunView {
        integration_id: run.integration_id.to_string(),
        window_start: timestamp(run.window_start),
        window_end: timestamp(run.window_end),
        status: run.status.clone(),
        rows: run.rows,
        started_at: timestamp(run.started_at),
        finished_at: run.finished_at.map(timestamp),
    })
}

fn consent_json(consent: &Consent) -> Value {
    shape(&PluginConsentView {
        org_id: consent.org.to_string(),
        target_kind: consent.target_kind.as_str().to_owned(),
        target_id: consent.target_id.to_string(),
        data_categories: consent
            .data_categories
            .iter()
            .map(|c| c.as_str().to_owned())
            .collect(),
        consented_at: timestamp(consent.consented_at),
        consented_by: shape(&consent.consented_by),
    })
}

fn export_cursor(raw: &str) -> Result<ExportCursor, Fault> {
    let (micros, id) = raw.split_once('.').ok_or_else(bad_request)?;
    let micros: i64 = micros.parse().map_err(|_| bad_request())?;
    Ok(ExportCursor {
        window_start: Timestamp::from_microsecond(micros).map_err(|_| bad_request())?,
        integration_id: id.parse().map_err(|_| bad_request())?,
    })
}

fn export_cursor_text(cursor: ExportCursor) -> String {
    format!(
        "{}.{}",
        cursor.window_start.as_microsecond(),
        cursor.integration_id
    )
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[schema(as = IntegrationScopeBody)]
pub(crate) enum ScopeBody {
    Global,
    Org {
        #[schema(value_type = String)]
        org_id: OrgId,
    },
    Team {
        #[schema(value_type = String)]
        team_id: TeamId,
    },
    Key {
        #[schema(value_type = String)]
        key_id: ApiKeyId,
    },
}

impl From<ScopeBody> for ScopeRef {
    fn from(body: ScopeBody) -> Self {
        match body {
            ScopeBody::Global => ScopeRef::Global,
            ScopeBody::Org { org_id } => ScopeRef::Org(org_id),
            ScopeBody::Team { team_id } => ScopeRef::Team(team_id),
            ScopeBody::Key { key_id } => ScopeRef::Key(key_id),
        }
    }
}

fn empty_config() -> Value {
    json!({})
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = IntegrationCreateBody)]
pub(crate) struct CreateBody {
    scope: ScopeBody,
    kind: String,
    name: String,
    #[serde(default = "empty_config")]
    #[schema(value_type = Object)]
    config: Value,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    credential_id: Option<CredentialId>,
    #[serde(default)]
    event_kinds: Vec<String>,
    #[serde(default)]
    suppress_inherited: bool,
    /// `none`, `redacted` or `full`.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    content: ContentMode,
}

fn double_option<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = IntegrationPatchBody)]
pub(crate) struct PatchBody {
    name: Option<String>,
    #[schema(value_type = Option<Object>)]
    config: Option<Value>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<CredentialId>>,
    event_kinds: Option<Vec<String>>,
    suppress_inherited: Option<bool>,
    /// `none`, `redacted` or `full`.
    #[schema(value_type = Option<String>)]
    content: Option<ContentMode>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct RewindBody {
    to_seq: u64,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PluginConsentBody)]
pub(crate) struct ConsentBody {
    #[schema(value_type = String)]
    org_id: OrgId,
    target_kind: String,
    target_id: String,
    data_categories: Vec<String>,
}

fn consent_target(raw: &str) -> Result<ConsentTarget, Fault> {
    ConsentTarget::from_str(raw).map_err(|_| bad_request())
}

type Api<A, S> = Arc<IntegrationsApi<A, S>>;

async fn list_integrations<A, S>(State(api): State<Api<A, S>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(&api, req, "/admin/v1/integrations", |call| async move {
        let query = ListQuery::parse(&call.parts)?;
        let after = query
            .cursor
            .as_deref()
            .map(|raw| raw.parse::<IntegrationId>().map_err(|_| bad_request()))
            .transpose()?;
        let page = call.admin.list(&call.actor, after, query.limit).await?;
        Ok(json_response(
            StatusCode::OK,
            &data_page_reply(
                page.items.iter().map(record_json).collect(),
                page.next.map(|id| id.to_string()),
            ),
        ))
    })
    .await
}

async fn create_integration<A, S>(State(api): State<Api<A, S>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(&api, req, "/admin/v1/integrations", |call| async move {
        let key = header_text(&call.parts, "idempotency-key").map(str::to_owned);
        let body: CreateBody = read_json(call.body).await?;
        let created = call
            .admin
            .create(
                &call.actor,
                NewIntegration {
                    scope: body.scope.into(),
                    kind: body.kind,
                    name: body.name,
                    config: body.config,
                    credential_id: body.credential_id,
                    event_kinds: body.event_kinds,
                    suppress_inherited: body.suppress_inherited,
                    content: body.content,
                },
                key.as_deref(),
            )
            .await?;
        let status = if created.replayed {
            StatusCode::OK
        } else {
            StatusCode::CREATED
        };
        let mut response = record_response(status, &created.record);
        if created.replayed {
            response
                .headers_mut()
                .insert("idempotent-replayed", HeaderValue::from_static("true"));
        }
        Ok(response)
    })
    .await
}

async fn get_integration<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}",
        |call| async move {
            let rec = call.admin.get(&call.actor, parse_id(&id)?).await?;
            Ok(record_response(StatusCode::OK, &rec))
        },
    )
    .await
}

async fn patch_integration<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}",
        |call| async move {
            let id: IntegrationId = parse_id(&id)?;
            let version = if_match(&call.parts)?;
            let body: PatchBody = read_json(call.body).await?;
            let rec = call
                .admin
                .update(
                    &call.actor,
                    id,
                    version,
                    IntegrationPatch {
                        name: body.name,
                        config: body.config,
                        credential_id: body.credential_id,
                        event_kinds: body.event_kinds,
                        suppress_inherited: body.suppress_inherited,
                        content: body.content,
                    },
                )
                .await?;
            Ok(record_response(StatusCode::OK, &rec))
        },
    )
    .await
}

async fn delete_integration<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}",
        |call| async move {
            call.admin.delete(&call.actor, parse_id(&id)?).await?;
            Ok(StatusCode::NO_CONTENT.into_response())
        },
    )
    .await
}

async fn test_integration<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/test",
        |call| async move {
            let summary = call.admin.test(&call.actor, parse_id(&id)?).await?;
            let (delivered, phase) = match summary.verdict {
                TestVerdict::Delivered => (true, None),
                TestVerdict::Failed(phase) => (false, Some(phase)),
            };
            Ok(json_response(
                StatusCode::OK,
                &shape(&IntegrationTestReply {
                    delivered,
                    phase: shape(&phase),
                    status: summary.status,
                    elapsed_ms: u64::try_from(summary.elapsed.as_millis()).unwrap_or(u64::MAX),
                    body: summary.body,
                }),
            ))
        },
    )
    .await
}

async fn integration_status<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/status",
        |call| async move {
            let status = call.admin.status(&call.actor, parse_id(&id)?).await?;
            Ok(json_response(StatusCode::OK, &status_json(&status)))
        },
    )
    .await
}

async fn pause_integration<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/pause",
        |call| async move {
            let rec = call.admin.pause(&call.actor, parse_id(&id)?).await?;
            Ok(record_response(StatusCode::OK, &rec))
        },
    )
    .await
}

async fn resume_integration<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/resume",
        |call| async move {
            let rec = call.admin.resume(&call.actor, parse_id(&id)?).await?;
            Ok(record_response(StatusCode::OK, &rec))
        },
    )
    .await
}

async fn rewind_integration<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/rewind",
        |call| async move {
            let id: IntegrationId = parse_id(&id)?;
            let body: RewindBody = read_json(call.body).await?;
            call.admin.rewind(&call.actor, id, body.to_seq).await?;
            Ok(json_response(
                StatusCode::OK,
                &shape(&IntegrationRewindReply {
                    cursor_seq: body.to_seq,
                }),
            ))
        },
    )
    .await
}

async fn list_dead_letters<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/dlq",
        |call| async move {
            let query = ListQuery::parse(&call.parts)?;
            let limit = query.limit.map(|limit| limit.min(DLQ_PAGE_MAX));
            let entries = call
                .admin
                .dead_letters(&call.actor, parse_id(&id)?, limit)
                .await?;
            let data: Vec<Value> = entries
                .iter()
                .map(|view| {
                    shape(&DeadLetterEntryView {
                        seq: view.seq,
                        event_id: view.entry.event.event_id.to_string(),
                        kind: view.entry.event.kind.as_str().to_owned(),
                        reason: shape(&view.entry.reason),
                        attempts: shape(&view.entry.attempts),
                        parked_at: timestamp(view.entry.parked_at),
                        had_content: view.entry.had_content,
                    })
                })
                .collect();
            Ok(json_response(StatusCode::OK, &data_reply(data)))
        },
    )
    .await
}

async fn replay_dead_letter<A, S>(
    State(api): State<Api<A, S>>,
    Path((id, seq)): Path<(String, u64)>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/dlq/{seq}/replay",
        |call| async move {
            let outcome = call
                .admin
                .replay_dead_letter(&call.actor, parse_id(&id)?, seq)
                .await?;
            Ok(json_response(
                StatusCode::OK,
                &shape(&DeadLetterReplayReply {
                    replayed: true,
                    content_expired: outcome.content_expired,
                }),
            ))
        },
    )
    .await
}

async fn discard_dead_letter<A, S>(
    State(api): State<Api<A, S>>,
    Path((id, seq)): Path<(String, u64)>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integrations/{id}/dlq/{seq}/discard",
        |call| async move {
            call.admin
                .discard_dead_letter(&call.actor, parse_id(&id)?, seq)
                .await?;
            Ok(StatusCode::NO_CONTENT.into_response())
        },
    )
    .await
}

async fn integration_kinds<A, S>(State(api): State<Api<A, S>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/integration-kinds",
        |call| async move {
            let kinds: Vec<Value> = call.admin.kinds().iter().map(kind_json).collect();
            Ok(json_response(StatusCode::OK, &data_reply(kinds)))
        },
    )
    .await
}

async fn list_exports<A, S>(State(api): State<Api<A, S>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(&api, req, "/admin/v1/exports", |call| async move {
        let query = ListQuery::parse(&call.parts)?;
        let after = query.cursor.as_deref().map(export_cursor).transpose()?;
        let page = call
            .admin
            .export_runs(&call.actor, after, query.limit)
            .await?;
        Ok(json_response(
            StatusCode::OK,
            &data_page_reply(
                page.items.iter().map(export_json).collect(),
                page.next.map(export_cursor_text),
            ),
        ))
    })
    .await
}

async fn run_export<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/exports/{integration_id}/run",
        |call| async move {
            call.admin.run_export(&call.actor, parse_id(&id)?).await?;
            Ok(StatusCode::ACCEPTED.into_response())
        },
    )
    .await
}

fn policy_ref(path: &str, id: &str) -> Result<PolicyRef, Fault> {
    match path.split('/').nth(3).unwrap_or_default() {
        "orgs" => Ok(PolicyRef::Org(parse_id(id)?)),
        "teams" => Ok(PolicyRef::Team(parse_id(id)?)),
        "keys" => Ok(PolicyRef::Key(parse_id(id)?)),
        _ => Err(not_found()),
    }
}

async fn get_policy<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/{owner}/{id}/logging-policy",
        |call| async move {
            let owner = policy_ref(call.parts.uri.path(), &id)?;
            let policy = call.admin.logging_policy(&call.actor, owner).await?;
            Ok(json_response(
                StatusCode::OK,
                &shape(&LoggingPolicyReply {
                    policy: shape(&policy),
                }),
            ))
        },
    )
    .await
}

async fn put_policy<A, S>(
    State(api): State<Api<A, S>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/{owner}/{id}/logging-policy",
        |call| async move {
            let owner = policy_ref(call.parts.uri.path(), &id)?;
            let policy: Option<LoggingPolicy> = read_json(call.body).await?;
            call.admin
                .put_logging_policy(&call.actor, owner, policy.clone())
                .await?;
            Ok(json_response(
                StatusCode::OK,
                &shape(&LoggingPolicyReply {
                    policy: shape(&policy),
                }),
            ))
        },
    )
    .await
}

async fn list_consents<A, S>(State(api): State<Api<A, S>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(&api, req, "/admin/v1/plugin-consents", |call| async move {
        let consents = call.admin.consents(&call.actor).await?;
        Ok(json_response(
            StatusCode::OK,
            &data_reply(consents.iter().map(consent_json).collect()),
        ))
    })
    .await
}

async fn put_consent<A, S>(State(api): State<Api<A, S>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(&api, req, "/admin/v1/plugin-consents", |call| async move {
        let body: ConsentBody = read_json(call.body).await?;
        let consent = call
            .admin
            .put_consent(
                &call.actor,
                body.org_id,
                consent_target(&body.target_kind)?,
                parse_ulid(&body.target_id)?,
                &body.data_categories,
            )
            .await?;
        Ok(json_response(StatusCode::OK, &consent_json(&consent)))
    })
    .await
}

async fn delete_consent<A, S>(
    State(api): State<Api<A, S>>,
    Path((org, kind, target)): Path<(String, String, String)>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    run(
        &api,
        req,
        "/admin/v1/plugin-consents/{org_id}/{target_kind}/{target_id}",
        |call| async move {
            call.admin
                .delete_consent(
                    &call.actor,
                    parse_id(&org)?,
                    consent_target(&kind)?,
                    parse_ulid(&target)?,
                )
                .await?;
            Ok(StatusCode::NO_CONTENT.into_response())
        },
    )
    .await
}

/// The `/admin/v1` routes of integrations.
pub fn router<A, S>(api: IntegrationsApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: AdminStore,
{
    let p = |path: &str| format!("{PREFIX}{path}");
    Router::new()
        .route(
            &p("/integrations"),
            get(list_integrations::<A, S>).post(create_integration::<A, S>),
        )
        .route(
            &p("/integrations/{id}"),
            get(get_integration::<A, S>)
                .patch(patch_integration::<A, S>)
                .delete(delete_integration::<A, S>),
        )
        .route(
            &p("/integrations/{id}/test"),
            post(test_integration::<A, S>),
        )
        .route(
            &p("/integrations/{id}/status"),
            get(integration_status::<A, S>),
        )
        .route(
            &p("/integrations/{id}/pause"),
            post(pause_integration::<A, S>),
        )
        .route(
            &p("/integrations/{id}/resume"),
            post(resume_integration::<A, S>),
        )
        .route(
            &p("/integrations/{id}/rewind"),
            post(rewind_integration::<A, S>),
        )
        .route(&p("/integrations/{id}/dlq"), get(list_dead_letters::<A, S>))
        .route(
            &p("/integrations/{id}/dlq/{seq}/replay"),
            post(replay_dead_letter::<A, S>),
        )
        .route(
            &p("/integrations/{id}/dlq/{seq}/discard"),
            post(discard_dead_letter::<A, S>),
        )
        .route(&p("/integration-kinds"), get(integration_kinds::<A, S>))
        .route(&p("/exports"), get(list_exports::<A, S>))
        .route(
            &p("/exports/{integration_id}/run"),
            post(run_export::<A, S>),
        )
        .route(
            &p("/orgs/{id}/logging-policy"),
            get(get_policy::<A, S>).put(put_policy::<A, S>),
        )
        .route(
            &p("/teams/{id}/logging-policy"),
            get(get_policy::<A, S>).put(put_policy::<A, S>),
        )
        .route(
            &p("/keys/{id}/logging-policy"),
            get(get_policy::<A, S>).put(put_policy::<A, S>),
        )
        .route(
            &p("/plugin-consents"),
            get(list_consents::<A, S>).put(put_consent::<A, S>),
        )
        .route(
            &p("/plugin-consents/{org_id}/{target_kind}/{target_id}"),
            axum::routing::delete(delete_consent::<A, S>),
        )
        .with_state(Arc::new(api))
}

/// Where an integration applies: `type` is `global`, `org`, `team` or `key`, with the ids of the
/// levels down to it.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IntegrationScopeView {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
}

/// An integration destination; the response also carries its version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IntegrationView {
    pub id: String,
    pub kind: String,
    pub scope: IntegrationScopeView,
    pub name: String,
    pub enabled: bool,
    #[schema(value_type = Object)]
    pub config: Value,
    pub credential_id: Option<String>,
    pub event_kinds: Vec<String>,
    pub suppress_inherited: bool,
    #[schema(value_type = String)]
    pub content: Value,
    pub version: u64,
    #[schema(value_type = Option<String>)]
    pub created_by: Value,
}

/// The result of sending a test event; `phase` names where a failed delivery stopped.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IntegrationTestReply {
    pub delivered: bool,
    #[schema(value_type = Option<String>)]
    pub phase: Value,
    pub status: Option<u16>,
    pub elapsed_ms: u64,
    pub body: String,
}

/// Delivery state of an integration; `state` is `active`, `stalled`, `misconfigured` or
/// `deferred_unlicensed` and `breaker` is `closed`, `open` or `half_open`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IntegrationStatusView {
    pub enabled: bool,
    pub state: String,
    pub cursor_seq: u64,
    pub watermark: u64,
    pub lag: u64,
    pub consecutive_failures: u32,
    pub breaker: String,
    pub next_attempt_at: String,
    pub last_error: Option<String>,
    pub dlq_depth: u64,
    pub gaps: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IntegrationRewindReply {
    pub cursor_seq: u64,
}

/// An event parked in the dead-letter queue.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DeadLetterEntryView {
    pub seq: u64,
    pub event_id: String,
    pub kind: String,
    #[schema(value_type = String)]
    pub reason: Value,
    #[schema(value_type = u32)]
    pub attempts: Value,
    pub parked_at: String,
    pub had_content: bool,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DeadLetterReplayReply {
    pub replayed: bool,
    pub content_expired: bool,
}

/// A destination kind the gateway can deliver to, with the JSON schema of its `config`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IntegrationKindView {
    pub id: String,
    pub aliases: Vec<String>,
    pub family: String,
    pub delivery: String,
    pub license_feature: Option<String>,
    #[schema(value_type = Option<Object>)]
    pub schema: Option<Value>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ExportRunView {
    pub integration_id: String,
    pub window_start: String,
    pub window_end: String,
    pub status: String,
    pub rows: u64,
    pub started_at: String,
    pub finished_at: Option<String>,
}

/// A redaction rule of a logging policy: `type` is `secrets`, `pii` (with `entities`) or `cel`
/// (with `expr`).
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RedactionRuleBody {
    Secrets,
    Pii { entities: Vec<String> },
    Cel { expr: String },
}

/// A logging policy as sent: every member defaults. `PUT` with `null` removes the policy.
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct LoggingPolicyBody {
    /// `none`, `redacted` or `full`.
    pub content: Option<String>,
    pub redaction: Option<Vec<RedactionRuleBody>>,
    pub max_content_bytes: Option<u32>,
    pub retention_days: Option<u16>,
    pub exclude_fields: Option<Vec<String>>,
    pub redact_identity: Option<bool>,
    pub header_allowlist: Option<Vec<String>>,
    pub allow_request_override: Option<bool>,
    pub allow_request_disable: Option<bool>,
}

/// A logging policy as stored.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LoggingPolicyView {
    pub content: String,
    pub redaction: Vec<RedactionRuleBody>,
    pub max_content_bytes: u32,
    pub retention_days: u16,
    pub exclude_fields: Vec<String>,
    pub redact_identity: bool,
    pub header_allowlist: Vec<String>,
    pub allow_request_override: bool,
    pub allow_request_disable: bool,
}

/// The policy an organization, team or key sets itself; `policy` is null when it sets none.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LoggingPolicyReply {
    #[schema(value_type = Option<LoggingPolicyView>)]
    pub policy: Value,
}

/// An organization's consent to share data categories with a plugin target.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PluginConsentView {
    pub org_id: String,
    pub target_kind: String,
    pub target_id: String,
    pub data_categories: Vec<String>,
    pub consented_at: String,
    #[schema(value_type = String)]
    pub consented_by: Value,
}
