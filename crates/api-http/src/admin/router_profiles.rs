//! `/admin/v1/router-profiles` (design §8.24.1, §8.11.4): the configuration of the smart routers.
//! A gateway-wide profile is the platform's, an organization's profile is its administrator's.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::HeaderValue;
use http::header::ETAG;
use litellm_app::router::smart::admin::{
    Created, ProfilePatch, ProfileRow, ProfileSpec, RouterProfileFlows, issues_json, profile_json,
};
use litellm_domain::ids::OrgId;
use litellm_domain::smart_routing::profile::RouterKind;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{created, ok, parsed, path_id};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: RouterProfileFlows,
{
    Router::new()
        .route(
            "/admin/v1/router-profiles",
            get(list::<Au, S>).post(create::<Au, S>),
        )
        .route(
            "/admin/v1/router-profiles/validate",
            post(validate::<Au, S>),
        )
        .route(
            "/admin/v1/router-profiles/{id}",
            get(read::<Au, S>)
                .patch(update::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// A profile as shown.
#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfileView {
    pub id: String,
    pub org_id: Option<String>,
    pub name: String,
    /// `semantic`, `complexity`, `adaptive` or `quality`.
    pub kind: String,
    #[schema(value_type = Object)]
    pub config: Value,
    pub default_target: Option<String>,
    pub tags: Vec<String>,
    pub version: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfilePage {
    pub items: Vec<RouterProfileView>,
    pub next_cursor: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfileIssueView {
    /// Where in the profile the rule was broken.
    pub path: String,
    /// The rule that was broken.
    pub code: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfileValidationReply {
    pub valid: bool,
    pub issues: Vec<RouterProfileIssueView>,
}

fn with_etag(mut resp: Response, version: u64) -> Response {
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{version}\"")) {
        resp.headers_mut().insert(ETAG, etag);
    }
    resp
}

/// A field present in a PATCH body, whether null or not.
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

fn owner(org_id: Option<&str>) -> Result<Option<OrgId>, AdminError> {
    org_id.map(|raw| parsed::<OrgId>(raw, "org_id")).transpose()
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RouterProfileCreateBody {
    /// The owning organization; absent for a gateway-wide profile.
    org_id: Option<String>,
    name: String,
    /// `semantic`, `complexity`, `adaptive` or `quality`; it never changes.
    kind: String,
    /// The document of the kind; a member the kind does not define is refused.
    #[schema(value_type = Object)]
    config: Value,
    default_target: Option<String>,
    tags: Option<Vec<String>>,
}

impl RouterProfileCreateBody {
    fn spec(self) -> Result<ProfileSpec, AdminError> {
        Ok(ProfileSpec {
            org: owner(self.org_id.as_deref())?,
            name: self.name,
            kind: parsed::<RouterKind>(&self.kind, "kind")?,
            config: self.config,
            default_target: self.default_target,
            tags: self.tags.unwrap_or_default(),
        })
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RouterProfileValidateBody {
    org_id: Option<String>,
    kind: String,
    #[schema(value_type = Object)]
    config: Value,
    default_target: Option<String>,
}

impl RouterProfileValidateBody {
    fn spec(self) -> Result<ProfileSpec, AdminError> {
        Ok(ProfileSpec {
            org: owner(self.org_id.as_deref())?,
            name: "validate".to_owned(),
            kind: parsed::<RouterKind>(&self.kind, "kind")?,
            config: self.config,
            default_target: self.default_target,
            tags: Vec::new(),
        })
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RouterProfilePatchBody {
    name: Option<String>,
    /// The whole document of the kind, replacing the stored one.
    #[schema(value_type = Option<Object>)]
    config: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    default_target: Option<Option<String>>,
    tags: Option<Vec<String>>,
}

impl RouterProfilePatchBody {
    fn patch(self) -> ProfilePatch {
        ProfilePatch {
            name: self.name,
            config: self.config,
            default_target: self.default_target,
            tags: self.tags,
        }
    }
}

#[utoipa::path(get, path = "/admin/v1/router-profiles", tag = "router-profiles", operation_id = "router_profiles_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = RouterProfilePage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after = page
        .cursor
        .as_deref()
        .map(|c| parsed(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st.service.list(&caller.actor, after, limit).await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|row| row.id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.iter().map(profile_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(post, path = "/admin/v1/router-profiles/validate", tag = "router-profiles", operation_id = "router_profiles_validate", request_body = RouterProfileValidateBody, responses((status = 200, description = "Every rule the profile breaks; nothing is written", body = RouterProfileValidationReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn validate<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: RouterProfileValidateBody = json_body(&parts.headers, body).await?;
    let issues = st.service.validate(&caller.actor, body.spec()?).await?;
    Ok(ok(&issues_json(&issues)))
}

#[utoipa::path(get, path = "/admin/v1/router-profiles/{id}", tag = "router-profiles", operation_id = "router_profiles_read", params(("id" = String, Path)), responses((status = 200, description = "The profile; ETag is its version", body = RouterProfileView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row: ProfileRow = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(with_etag(ok(&profile_json(&row)), row.version))
}

#[utoipa::path(post, path = "/admin/v1/router-profiles", tag = "router-profiles", operation_id = "router_profiles_create", request_body = RouterProfileCreateBody, params(("Idempotency-Key" = String, Header)), responses((status = 201, body = RouterProfileView), (status = 200, description = "A replay of an earlier create", body = RouterProfileView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: RouterProfileCreateBody = json_body(&parts.headers, body).await?;
    match st
        .service
        .create(&caller.actor, &idem, body.spec()?)
        .await?
    {
        Created::New(row) => Ok(with_etag(created(&profile_json(&row)), row.version)),
        Created::Replay(original) => Ok(ok(&original)),
    }
}

#[utoipa::path(patch, path = "/admin/v1/router-profiles/{id}", tag = "router-profiles", operation_id = "router_profiles_update", request_body = RouterProfilePatchBody, params(("id" = String, Path), ("If-Match" = String, Header, description = "the quoted version last read")), responses((status = 200, body = RouterProfileView), (status = 409, description = "version_conflict", body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: RouterProfilePatchBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .update(&caller.actor, path_id(&id)?, version, body.patch())
        .await?;
    Ok(with_etag(ok(&profile_json(&row)), row.version))
}

#[utoipa::path(delete, path = "/admin/v1/router-profiles/{id}", tag = "router-profiles", operation_id = "router_profiles_delete", params(("id" = String, Path), ("If-Match" = Option<String>, Header)), responses((status = 204, description = "Deleted"), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, description = "a model group still uses the profile, or the version changed", body = crate::admin::openapi::ErrorEnvelope)))]
async fn remove<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete(&caller.actor, path_id(&id)?, if_match.0)
        .await?;
    Ok(super::no_content())
}
