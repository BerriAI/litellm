//! The management routes of guardrails under `/admin/v1` (design §8.22.6): instances, their
//! review, their mounts, a trial run of a draft and the driver listing.
//!
//! The edge only authenticates, reads the body under a fixed limit and renders. Which rows a
//! caller may see and change is decided by `litellm-app` from the stored rows. A refusal is a
//! fixed code, the only caller text it can carry is the caller's own field path.

use std::future::Future;
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::request::Parts;
use axum::response::Response;
use axum::routing::{get, post};
use http::{HeaderValue, StatusCode, header};
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::guardrails::admin::{
    Actor, DriverInfo, GuardrailAdmin, GuardrailAdminError, GuardrailAdminRepo, GuardrailConfigRow,
    GuardrailPatch, MountScope, NewGuardrail, TrialOutcome,
};
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, GuardrailId, ModelGroupId, OrgId, ProjectId, TeamId,
};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

use crate::admin::{data_page_reply, shape};
use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;

pub const MAX_BODY_BYTES: usize = 1_048_576;
const PREFIX: &str = "/admin/v1";

pub struct GuardrailsApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub admin: Arc<GuardrailAdmin<S>>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

struct Call<S> {
    admin: Arc<GuardrailAdmin<S>>,
    actor: Actor,
    parts: Parts,
    body: Body,
}

pub(crate) struct Fault(Box<Response>);

impl Fault {
    pub(crate) fn into_response(self) -> Response {
        *self.0
    }

    pub(crate) fn new(response: Response) -> Fault {
        Fault(Box::new(response))
    }
}

impl From<GuardrailAdminError> for Fault {
    fn from(error: GuardrailAdminError) -> Self {
        Fault::new(admin_error(&error))
    }
}

pub(crate) type Reply = Result<Response, Fault>;

pub(crate) fn error_body(
    status: StatusCode,
    code: &str,
    message: &str,
    field: Option<&str>,
) -> Response {
    let mut error = json!({ "code": code, "message": message });
    if let (Some(field), Some(map)) = (field, error.as_object_mut()) {
        map.insert("field".to_owned(), Value::String(field.to_owned()));
    }
    json_response(status, &json!({ "error": error }))
}

pub(crate) fn bad_request() -> Fault {
    Fault::new(error_body(
        StatusCode::BAD_REQUEST,
        "invalid_request",
        "the request is malformed",
        None,
    ))
}

pub(crate) fn not_found() -> Fault {
    Fault::new(admin_error(&GuardrailAdminError::NotFound))
}

pub(crate) fn admin_error(error: &GuardrailAdminError) -> Response {
    match error {
        GuardrailAdminError::NotFound => error_body(
            StatusCode::NOT_FOUND,
            "not_found",
            "the resource does not exist",
            None,
        ),
        GuardrailAdminError::Forbidden => error_body(
            StatusCode::FORBIDDEN,
            "forbidden",
            "the caller may not do this",
            None,
        ),
        GuardrailAdminError::LicenseRequired(feature) => fail(
            &AppError::Auth(AuthError::LicenseRequired { feature: *feature }),
            ErrorProtocol::OpenAi,
        ),
        GuardrailAdminError::Invalid { field, code } => error_body(
            StatusCode::UNPROCESSABLE_ENTITY,
            code,
            "the value is not acceptable",
            Some(field),
        ),
        GuardrailAdminError::Conflict(code) => {
            error_body(StatusCode::CONFLICT, code, "the request conflicts", None)
        }
        GuardrailAdminError::VersionRequired => error_body(
            StatusCode::PRECONDITION_REQUIRED,
            "version_required",
            "send the version in If-Match",
            None,
        ),
        GuardrailAdminError::VersionMismatch => error_body(
            StatusCode::PRECONDITION_FAILED,
            "version_mismatch",
            "the version in If-Match is not the current one",
            None,
        ),
        GuardrailAdminError::Unavailable => error_body(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
            "the service is unavailable",
            None,
        ),
    }
}

async fn run<A, S, F, Fut>(
    api: &GuardrailsApi<A, S>,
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
    let edge = AdminEdge {
        trusted_proxies: &api.trusted_proxies,
        identity_header_names: &api.identity_header_names,
        webhook_header_names: &api.webhook_header_names,
    };
    let actor = match authenticate(api.auth.as_ref(), edge, &parts, route).await {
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

pub(crate) struct AdminEdge<'a> {
    pub(crate) trusted_proxies: &'a TrustedProxies,
    pub(crate) identity_header_names: &'a [String],
    pub(crate) webhook_header_names: &'a [String],
}

pub(crate) async fn authenticate<A>(
    auth: &A,
    edge: AdminEdge<'_>,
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
        edge.trusted_proxies,
        route,
        edge.identity_header_names,
        edge.webhook_header_names,
    );
    auth.authenticate_admin(creds.as_ref(), &ctx)
        .await
        .map_err(|e| refused(e.into()))
}

pub(crate) async fn read_json<T: serde::de::DeserializeOwned>(body: Body) -> Result<T, Fault> {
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

pub(crate) fn parse_id<T: FromStr>(raw: &str) -> Result<T, Fault> {
    raw.parse().map_err(|_| not_found())
}

fn if_match(parts: &Parts) -> Result<Option<u64>, Fault> {
    let Some(raw) = parts.headers.get("if-match").and_then(|v| v.to_str().ok()) else {
        return Ok(None);
    };
    raw.trim()
        .trim_start_matches("W/")
        .trim_matches('"')
        .parse()
        .map(Some)
        .map_err(|_| bad_request())
}

pub(crate) struct ListQuery {
    pub(crate) limit: Option<u32>,
    pub(crate) cursor: Option<String>,
}

impl ListQuery {
    pub(crate) fn parse(parts: &Parts) -> Result<ListQuery, Fault> {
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

fn row_json(row: &GuardrailConfigRow) -> Value {
    shape(&GuardrailView {
        id: row.id.to_string(),
        name: row.name.clone(),
        driver: row.driver.clone(),
        group_name: row.group_name.clone(),
        modes: row.modes.iter().map(|m| m.name().to_owned()).collect(),
        params: row.params.clone(),
        credential_id: row.credential_id.map(|c| c.to_string()),
        default_on: row.default_on,
        enforced: row.enforced,
        priority: row.priority,
        weight: row.weight,
        run_in_parallel: row.run_in_parallel,
        scan_raw_request: row.scan_raw_request,
        stream_policy: row.stream_policy.clone(),
        on_unreachable: row.on_unreachable.map(|f| f.as_str().to_owned()),
        on_error: row.on_error.map(|f| f.as_str().to_owned()),
        timeout_ms: row.timeout_ms,
        num_retries: row.num_retries,
        owner_org: row.owner_org.map(|o| o.to_string()),
        status: row.status.as_str().to_owned(),
        version: row.version,
    })
}

fn row_response(status: StatusCode, row: &GuardrailConfigRow) -> Response {
    let mut response = json_response(status, &row_json(row));
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{}\"", row.version)) {
        response.headers_mut().insert(header::ETAG, etag);
    }
    response
}

fn mount_view(scope: &MountScope) -> GuardrailMountView {
    let (kind, id) = match scope {
        MountScope::Org(id) => ("org", id.to_string()),
        MountScope::Team(id) => ("team", id.to_string()),
        MountScope::Project(id) => ("project", id.to_string()),
        MountScope::Key(id) => ("key", id.to_string()),
        MountScope::ModelGroup(id) => ("model_group", id.to_string()),
        MountScope::Deployment(id) => ("deployment", id.to_string()),
    };
    GuardrailMountView {
        kind: kind.to_owned(),
        id,
    }
}

fn driver_view(info: &DriverInfo) -> GuardrailDriverView {
    GuardrailDriverView {
        name: info.name.to_owned(),
        registered: info.registered,
        modes: info.modes.iter().map(|m| (*m).to_owned()).collect(),
        license_feature: info.license_feature.map(str::to_owned),
        data_categories: info
            .data_categories
            .iter()
            .map(|c| (*c).to_owned())
            .collect(),
        request_overridable: info
            .request_overridable
            .iter()
            .map(|f| (*f).to_owned())
            .collect(),
        default_api_base: info.default_api_base.map(str::to_owned),
    }
}

fn trial_json(outcome: &TrialOutcome) -> Value {
    shape(&GuardrailTrialReply {
        verdict: outcome.verdict.to_owned(),
        reason: outcome.reason.clone(),
        texts: outcome.texts.clone(),
        detection: outcome.detection.as_ref().map(|d| GuardrailDetectionView {
            categories: d.categories.iter().map(|c| c.as_str().to_owned()).collect(),
        }),
        took_ms: u64::try_from(outcome.took.as_millis()).unwrap_or(u64::MAX),
    })
}

fn double_option<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = GuardrailCreateBody)]
pub(crate) struct CreateBody {
    owner_org: Option<String>,
    name: String,
    driver: String,
    group_name: Option<String>,
    modes: Vec<String>,
    #[serde(default = "empty_params")]
    #[schema(value_type = Object)]
    params: Value,
    credential_id: Option<String>,
    #[serde(default)]
    default_on: bool,
    #[serde(default)]
    enforced: bool,
    #[serde(default)]
    priority: i32,
    #[serde(default = "one")]
    weight: u32,
    #[serde(default)]
    run_in_parallel: bool,
    #[serde(default)]
    scan_raw_request: bool,
    stream_policy: Option<String>,
    on_unreachable: Option<String>,
    on_error: Option<String>,
    timeout_ms: Option<u32>,
    num_retries: Option<u8>,
}

fn empty_params() -> Value {
    json!({})
}

fn one() -> u32 {
    1
}

impl CreateBody {
    fn into_new(self) -> Result<NewGuardrail, Fault> {
        Ok(NewGuardrail {
            owner: self
                .owner_org
                .map(|raw| raw.parse::<OrgId>().map_err(|_| bad_request()))
                .transpose()?,
            name: self.name,
            driver: self.driver,
            group_name: self.group_name,
            modes: self.modes,
            params: self.params,
            credential_id: self
                .credential_id
                .map(|raw| raw.parse::<CredentialId>().map_err(|_| bad_request()))
                .transpose()?,
            default_on: self.default_on,
            enforced: self.enforced,
            priority: self.priority,
            weight: self.weight,
            run_in_parallel: self.run_in_parallel,
            scan_raw_request: self.scan_raw_request,
            stream_policy: self.stream_policy,
            on_unreachable: self.on_unreachable,
            on_error: self.on_error,
            timeout_ms: self.timeout_ms,
            num_retries: self.num_retries,
        })
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = GuardrailPatchBody)]
pub(crate) struct PatchBody {
    name: Option<String>,
    driver: Option<String>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    group_name: Option<Option<String>>,
    modes: Option<Vec<String>>,
    #[schema(value_type = Option<Object>)]
    params: Option<Value>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<String>>,
    default_on: Option<bool>,
    enforced: Option<bool>,
    priority: Option<i32>,
    weight: Option<u32>,
    run_in_parallel: Option<bool>,
    scan_raw_request: Option<bool>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    stream_policy: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    on_unreachable: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    on_error: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<u32>)]
    timeout_ms: Option<Option<u32>>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<u8>)]
    num_retries: Option<Option<u8>>,
}

impl PatchBody {
    fn into_patch(self) -> Result<GuardrailPatch, Fault> {
        let credential_id = match self.credential_id {
            None => None,
            Some(None) => Some(None),
            Some(Some(raw)) => Some(Some(
                raw.parse::<CredentialId>().map_err(|_| bad_request())?,
            )),
        };
        Ok(GuardrailPatch {
            name: self.name,
            driver: self.driver,
            group_name: self.group_name,
            modes: self.modes,
            params: self.params,
            credential_id,
            default_on: self.default_on,
            enforced: self.enforced,
            priority: self.priority,
            weight: self.weight,
            run_in_parallel: self.run_in_parallel,
            scan_raw_request: self.scan_raw_request,
            stream_policy: self.stream_policy,
            on_unreachable: self.on_unreachable,
            on_error: self.on_error,
            timeout_ms: self.timeout_ms,
            num_retries: self.num_retries,
        })
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = GuardrailTrialBody)]
pub(crate) struct TrialBody {
    draft: CreateBody,
    mode: String,
    texts: Vec<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = GuardrailMountBody)]
pub(crate) struct MountBody {
    scopes: Vec<MountItem>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = GuardrailMountItem)]
pub(crate) struct MountItem {
    /// `org`, `team`, `project`, `key`, `model_group` or `deployment`.
    #[serde(rename = "type")]
    kind: String,
    id: String,
}

impl MountItem {
    fn into_scope(self) -> Result<MountScope, Fault> {
        let id = self.id;
        Ok(match self.kind.as_str() {
            "org" => MountScope::Org(id.parse::<OrgId>().map_err(|_| bad_request())?),
            "team" => MountScope::Team(id.parse::<TeamId>().map_err(|_| bad_request())?),
            "project" => MountScope::Project(id.parse::<ProjectId>().map_err(|_| bad_request())?),
            "key" => MountScope::Key(id.parse::<ApiKeyId>().map_err(|_| bad_request())?),
            "model_group" => {
                MountScope::ModelGroup(id.parse::<ModelGroupId>().map_err(|_| bad_request())?)
            }
            "deployment" => {
                MountScope::Deployment(id.parse::<DeploymentId>().map_err(|_| bad_request())?)
            }
            _ => return Err(bad_request()),
        })
    }
}

fn mounts_response(scopes: &[MountScope]) -> Response {
    json_response(
        StatusCode::OK,
        &shape(&GuardrailMountsReply {
            scopes: scopes.iter().map(mount_view).collect(),
        }),
    )
}

async fn list_guardrails<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(&api, req, "/admin/v1/guardrails", |call| async move {
        let query = ListQuery::parse(&call.parts)?;
        let after = query
            .cursor
            .as_deref()
            .map(parse_id::<GuardrailId>)
            .transpose()?;
        let page = call.admin.list(&call.actor, after, query.limit).await?;
        Ok(json_response(
            StatusCode::OK,
            &data_page_reply(
                page.items.iter().map(row_json).collect(),
                page.next.map(|id| id.to_string()),
            ),
        ))
    })
    .await
}

async fn create_guardrail<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(&api, req, "/admin/v1/guardrails", |call| async move {
        let key = call
            .parts
            .headers
            .get("idempotency-key")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let body: CreateBody = read_json(call.body).await?;
        let created = call
            .admin
            .create(&call.actor, body.into_new()?, key.as_deref())
            .await?;
        let status = if created.replayed {
            StatusCode::OK
        } else {
            StatusCode::CREATED
        };
        let mut response = row_response(status, &created.row);
        if created.replayed {
            response
                .headers_mut()
                .insert("idempotent-replayed", HeaderValue::from_static("true"));
        }
        Ok(response)
    })
    .await
}

async fn get_guardrail<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(&api, req, "/admin/v1/guardrails/{id}", |call| async move {
        let row = call
            .admin
            .get(&call.actor, parse_id::<GuardrailId>(&id)?)
            .await?;
        Ok(row_response(StatusCode::OK, &row))
    })
    .await
}

async fn patch_guardrail<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(&api, req, "/admin/v1/guardrails/{id}", |call| async move {
        let id = parse_id::<GuardrailId>(&id)?;
        let version = if_match(&call.parts)?;
        let body: PatchBody = read_json(call.body).await?;
        let row = call
            .admin
            .update(&call.actor, id, version, body.into_patch()?)
            .await?;
        Ok(row_response(StatusCode::OK, &row))
    })
    .await
}

async fn delete_guardrail<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(&api, req, "/admin/v1/guardrails/{id}", |call| async move {
        call.admin
            .delete(&call.actor, parse_id::<GuardrailId>(&id)?)
            .await?;
        Ok(json_response(StatusCode::NO_CONTENT, &Value::Null))
    })
    .await
}

async fn review_guardrail<A, S>(
    api: Arc<GuardrailsApi<A, S>>,
    id: String,
    req: Request,
    approve: bool,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/guardrails/{id}/review",
        |call| async move {
            let row = call
                .admin
                .review(&call.actor, parse_id::<GuardrailId>(&id)?, approve)
                .await?;
            Ok(row_response(StatusCode::OK, &row))
        },
    )
    .await
}

async fn approve_guardrail<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    review_guardrail(api, id, req, true).await
}

async fn reject_guardrail<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    review_guardrail(api, id, req, false).await
}

async fn get_mounts<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/guardrails/{id}/mounts",
        |call| async move {
            let scopes = call
                .admin
                .mounts(&call.actor, parse_id::<GuardrailId>(&id)?)
                .await?;
            Ok(mounts_response(&scopes))
        },
    )
    .await
}

async fn put_mounts<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/guardrails/{id}/mounts",
        |call| async move {
            let id = parse_id::<GuardrailId>(&id)?;
            let body: MountBody = read_json(call.body).await?;
            let scopes = body
                .scopes
                .into_iter()
                .map(MountItem::into_scope)
                .collect::<Result<Vec<_>, _>>()?;
            let stored = call.admin.replace_mounts(&call.actor, id, scopes).await?;
            Ok(mounts_response(&stored))
        },
    )
    .await
}

async fn trial_guardrail<A, S>(
    State(api): State<Arc<GuardrailsApi<A, S>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(&api, req, "/admin/v1/guardrails/test", |call| async move {
        let body: TrialBody = read_json(call.body).await?;
        let outcome = call
            .admin
            .trial(
                &call.actor,
                body.draft.into_new()?,
                (&body.mode, body.texts),
            )
            .await?;
        Ok(json_response(StatusCode::OK, &trial_json(&outcome)))
    })
    .await
}

async fn list_drivers<A, S>(State(api): State<Arc<GuardrailsApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/guardrail-drivers",
        |call| async move {
            Ok(json_response(
                StatusCode::OK,
                &shape(&GuardrailDriversReply {
                    data: call.admin.drivers().iter().map(driver_view).collect(),
                    decision_model_providers: Vec::new(),
                }),
            ))
        },
    )
    .await
}

pub fn router<A, S>(api: GuardrailsApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: GuardrailAdminRepo + 'static,
{
    let p = |path: &str| format!("{PREFIX}{path}");
    Router::new()
        .route(
            &p("/guardrails"),
            get(list_guardrails::<A, S>).post(create_guardrail::<A, S>),
        )
        .route(&p("/guardrails/test"), post(trial_guardrail::<A, S>))
        .route(
            &p("/guardrails/{id}"),
            get(get_guardrail::<A, S>)
                .patch(patch_guardrail::<A, S>)
                .delete(delete_guardrail::<A, S>),
        )
        .route(
            &p("/guardrails/{id}/approve"),
            post(approve_guardrail::<A, S>),
        )
        .route(
            &p("/guardrails/{id}/reject"),
            post(reject_guardrail::<A, S>),
        )
        .route(
            &p("/guardrails/{id}/mounts"),
            get(get_mounts::<A, S>).put(put_mounts::<A, S>),
        )
        .route(&p("/guardrail-drivers"), get(list_drivers::<A, S>))
        .with_state(Arc::new(api))
}

/// A guardrail instance; the response also carries its version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailView {
    pub id: String,
    pub name: String,
    pub driver: String,
    pub group_name: Option<String>,
    pub modes: Vec<String>,
    #[schema(value_type = Object)]
    pub params: Value,
    pub credential_id: Option<String>,
    pub default_on: bool,
    pub enforced: bool,
    pub priority: i32,
    pub weight: u32,
    pub run_in_parallel: bool,
    pub scan_raw_request: bool,
    pub stream_policy: Option<String>,
    pub on_unreachable: Option<String>,
    pub on_error: Option<String>,
    pub timeout_ms: Option<u32>,
    pub num_retries: Option<u8>,
    pub owner_org: Option<String>,
    pub status: String,
    pub version: u64,
}

/// A scope a guardrail is mounted on; `type` is `org`, `team`, `project`, `key`, `model_group` or
/// `deployment`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailMountView {
    #[serde(rename = "type")]
    pub kind: String,
    pub id: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailMountsReply {
    pub scopes: Vec<GuardrailMountView>,
}

/// What a detection found: the categories of data.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailDetectionView {
    pub categories: Vec<String>,
}

/// The outcome of a trial run of a draft guardrail over texts.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailTrialReply {
    pub verdict: String,
    pub reason: Option<String>,
    pub texts: Vec<String>,
    pub detection: Option<GuardrailDetectionView>,
    pub took_ms: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailDriverView {
    pub name: String,
    pub registered: bool,
    pub modes: Vec<String>,
    pub license_feature: Option<String>,
    pub data_categories: Vec<String>,
    pub request_overridable: Vec<String>,
    pub default_api_base: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailDriversReply {
    pub data: Vec<GuardrailDriverView>,
    pub decision_model_providers: Vec<String>,
}
