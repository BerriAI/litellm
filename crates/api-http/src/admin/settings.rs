//! `/admin/v1/settings/{namespace}`, `ui-settings`, `hub-settings`, the branding uploads and the
//! public `/ui/v1/logo` and `/ui/v1/favicon` (design §8.11.9; plan P10 Task 33).

use std::sync::Arc;

use axum::Router;
use axum::body::to_bytes;
use axum::extract::{Path, Query, RawQuery, Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, put};
use http::header::{CACHE_CONTROL, CONTENT_SECURITY_POLICY, CONTENT_TYPE, ETAG, IF_NONE_MATCH};
use http::{HeaderMap, HeaderValue, StatusCode};
use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::settings::{AssetKind, Namespace, SettingView, SettingsFlows};
use litellm_domain::admin::settings::MAX_ASSET_BYTES;
use litellm_domain::ids::{OrgId, TeamId};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, json_body};
use super::openapi::SettingReply;
use super::{ok, path_id, query_param, shape};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SettingsFlows,
{
    Router::new()
        .route(
            "/admin/v1/settings/{namespace}",
            get(read::<Au, S>).put(write::<Au, S>),
        )
        .route(
            "/admin/v1/ui-settings",
            get(read_fixed::<Au, S, UI>).put(write_fixed::<Au, S, UI>),
        )
        .route(
            "/admin/v1/hub-settings",
            get(read_fixed::<Au, S, HUB>).put(write_fixed::<Au, S, HUB>),
        )
        .route(
            "/admin/v1/tenant-defaults/{kind}",
            get(read_defaults::<Au, S>).put(write_defaults::<Au, S>),
        )
        .route("/admin/v1/ui-settings/logo", put(upload_logo::<Au, S>))
        .route(
            "/admin/v1/ui-settings/favicon",
            put(upload_favicon::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// The public branding images: no authentication, the image is public by design.
pub fn public_router<S: SettingsFlows>(service: Arc<S>) -> Router {
    Router::new()
        .route("/ui/v1/logo", get(public_logo::<S>))
        .route("/ui/v1/favicon", get(public_favicon::<S>))
        .with_state(service)
}

/// `?org_id=` and `?team_id=`: the override of an organization or of a team inside it, which only the
/// request log policy has.
#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct OverrideQuery {
    org_id: Option<String>,
    team_id: Option<String>,
}

impl OverrideQuery {
    /// The override this names; `None` for the platform value. A team needs its organization.
    fn target(&self) -> Result<Option<(OrgId, Option<TeamId>)>, AdminError> {
        match (&self.org_id, &self.team_id) {
            (None, None) => Ok(None),
            (Some(org), team) => Ok(Some((
                path_id::<OrgId>(org)?,
                team.as_deref().map(path_id::<TeamId>).transpose()?,
            ))),
            (None, Some(_)) => Err(AdminError::bad_request(
                "`team_id` needs `org_id`, the organization the team belongs to",
            )),
        }
    }
}

const UI: u8 = 0;
const HUB: u8 = 1;

fn fixed(which: u8) -> Namespace {
    if which == UI {
        Namespace::UiSettings
    } else {
        Namespace::Hub
    }
}

fn namespace(raw: &str) -> Result<Namespace, AdminError> {
    match Namespace::parse(raw) {
        // `ui-settings` and `hub` have their own routes with the same behavior.
        Some(ns) => Ok(ns),
        None => Err(AdminError::not_found()),
    }
}

fn view(ns: Namespace, setting: &SettingView) -> Response {
    let mut resp = ok(&shape(&SettingReply {
        namespace: ns.name().to_owned(),
        value: setting.value.clone(),
        version: setting.version,
    }));
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{}\"", setting.version)) {
        resp.headers_mut().insert(ETAG, etag);
    }
    resp
}

#[utoipa::path(get, path = "/admin/v1/settings/{namespace}", tag = "settings", operation_id = "settings_read", params(("namespace" = String, Path, description = "pricing, routing-defaults, request-logging, websearch-interception, observability, release-check, ui-settings, hub"), ("org_id" = Option<String>, Query, description = "an organization override, request-logging only"), ("team_id" = Option<String>, Query, description = "a team override inside org_id, request-logging only")), responses((status = 200, body = crate::admin::openapi::SettingReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(raw): Path<String>,
    Query(over): Query<OverrideQuery>,
) -> Result<Response, AdminError> {
    let ns = namespace(&raw)?;
    if let Some((org, team)) = over.target()? {
        let setting = st
            .service
            .get_override(&caller.actor, ns, org, team)
            .await?;
        return Ok(view(ns, &setting));
    }
    let setting = st.service.get(&caller.actor, ns).await?;
    Ok(view(ns, &setting))
}

async fn read_fixed<Au: AdminAuthority, S: SettingsFlows, const W: u8>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let ns = fixed(W);
    let setting = st.service.get(&caller.actor, ns).await?;
    Ok(view(ns, &setting))
}

async fn put_value<Au: AdminAuthority, S: SettingsFlows>(
    st: &Group<Au, S>,
    caller: &AdminCaller,
    ns: Namespace,
    over: Option<(OrgId, Option<TeamId>)>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let value: Value = json_body(&parts.headers, body).await?;
    let stored = match over {
        Some((org, team)) => {
            st.service
                .put_override(&caller.actor, ns, org, team, &value, if_match.0)
                .await?
        }
        None => {
            st.service
                .put(&caller.actor, ns, &value, if_match.0)
                .await?
        }
    };
    Ok(view(ns, &stored))
}

#[utoipa::path(put, path = "/admin/v1/settings/{namespace}", tag = "settings", request_body = Object, params(("namespace" = String, Path), ("org_id" = Option<String>, Query), ("team_id" = Option<String>, Query), ("If-Match" = Option<String>, Header)), responses((status = 200, body = crate::admin::openapi::SettingReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn write<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(raw): Path<String>,
    Query(over): Query<OverrideQuery>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let ns = namespace(&raw)?;
    put_value(&st, &caller, ns, over.target()?, if_match, req).await
}

async fn write_fixed<Au: AdminAuthority, S: SettingsFlows, const W: u8>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    put_value(&st, &caller, fixed(W), None, if_match, req).await
}

/// `team` or `user`: the tenant defaults a new team or a new user starts with.
fn defaults_namespace(kind: &str) -> Result<Namespace, AdminError> {
    match kind {
        "team" => Ok(Namespace::TenantDefaultsTeam),
        "user" => Ok(Namespace::TenantDefaultsUser),
        _ => Err(AdminError::not_found()),
    }
}

/// `?org_id=` selects an organization's own row; without it the platform row.
fn defaults_org(query: &Option<String>) -> Result<Option<OrgId>, AdminError> {
    query_param::<OrgId>(query, "org_id")
}

async fn read_defaults<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(kind): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let ns = defaults_namespace(&kind)?;
    let org = defaults_org(&query)?;
    let setting = st.service.get_defaults(&caller.actor, ns, org).await?;
    Ok(view(ns, &setting))
}

async fn write_defaults<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(kind): Path<String>,
    RawQuery(query): RawQuery,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let ns = defaults_namespace(&kind)?;
    let org = defaults_org(&query)?;
    let (parts, body) = req.into_parts();
    let value: Value = json_body(&parts.headers, body).await?;
    let stored = st
        .service
        .put_defaults(&caller.actor, ns, org, &value, if_match.0)
        .await?;
    Ok(view(ns, &stored))
}

async fn upload<Au: AdminAuthority, S: SettingsFlows>(
    st: Group<Au, S>,
    caller: AdminCaller,
    kind: AssetKind,
    req: Request,
) -> Result<Response, AdminError> {
    let (_, body) = req.into_parts();
    let bytes = to_bytes(body, MAX_ASSET_BYTES + 1)
        .await
        .map_err(|_| AdminError::from(AdminFailure::PayloadTooLarge))?;
    st.service
        .upload_asset(&caller.actor, kind, bytes.to_vec())
        .await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

#[utoipa::path(put, path = "/admin/v1/ui-settings/logo", tag = "settings", request_body(content = Vec<u8>, content_type = "application/octet-stream"), responses((status = 204, description = "Stored"), (status = 413, body = crate::admin::openapi::ErrorEnvelope), (status = 415, description = "Not a bitmap", body = crate::admin::openapi::ErrorEnvelope), (status = 403, description = "forbidden or license_required", body = crate::admin::openapi::ErrorEnvelope)))]
async fn upload_logo<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    upload(st, caller, AssetKind::Logo, req).await
}

#[utoipa::path(put, path = "/admin/v1/ui-settings/favicon", tag = "settings", request_body(content = Vec<u8>, content_type = "application/octet-stream"), responses((status = 204, description = "Stored"), (status = 413, body = crate::admin::openapi::ErrorEnvelope), (status = 415, body = crate::admin::openapi::ErrorEnvelope), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn upload_favicon<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    upload(st, caller, AssetKind::Favicon, req).await
}

async fn public<S: SettingsFlows>(service: &S, kind: AssetKind, headers: &HeaderMap) -> Response {
    let asset = match service.public_asset(kind).await {
        Ok(Some(asset)) => asset,
        Ok(None) => return StatusCode::NOT_FOUND.into_response(),
        Err(_) => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    };
    let unchanged = headers
        .get(IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|tags| tags.split(',').any(|tag| tag.trim() == asset.etag));
    let mut resp = if unchanged {
        StatusCode::NOT_MODIFIED.into_response()
    } else {
        asset.bytes.into_response()
    };
    let h = resp.headers_mut();
    if !unchanged && let Ok(ct) = HeaderValue::from_str(&asset.content_type) {
        h.insert(CONTENT_TYPE, ct);
    }
    if let Ok(etag) = HeaderValue::from_str(&asset.etag) {
        h.insert(ETAG, etag);
    }
    h.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert(
        http::header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        CONTENT_SECURITY_POLICY,
        HeaderValue::from_static("default-src 'none'; sandbox"),
    );
    resp
}

#[utoipa::path(get, path = "/ui/v1/logo", tag = "console", responses((status = 200, description = "The logo image", content_type = "image/png"), (status = 404, description = "None set")))]
async fn public_logo<S: SettingsFlows>(State(s): State<Arc<S>>, headers: HeaderMap) -> Response {
    public(s.as_ref(), AssetKind::Logo, &headers).await
}

#[utoipa::path(get, path = "/ui/v1/favicon", tag = "console", responses((status = 200, description = "The favicon image", content_type = "image/png"), (status = 404, description = "None set")))]
async fn public_favicon<S: SettingsFlows>(State(s): State<Arc<S>>, headers: HeaderMap) -> Response {
    public(s.as_ref(), AssetKind::Favicon, &headers).await
}
