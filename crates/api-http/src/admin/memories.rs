//! `/admin/v1/memories` (design §8.23.5, §8.23.26): the administrator's view of the encrypted
//! key value memory, by organization, user and team. A listing never carries a value; a read or an
//! edit shows it only to an actor that may write the row. Updates carry `If-Match`.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::platform::memory::MemoryAdminFilter;
use litellm_app::platform::memory::{
    AdminMemory, AdminMemoryEdit, MemoryAdminError, MemoryAdminFlows,
};
use litellm_domain::ids::{MemoryId, OrgId, TeamId, UserId};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{no_content, ok, page_reply, path_id, query_param, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: MemoryAdminFlows,
{
    Router::new()
        .route("/admin/v1/memories", get(list::<Au, S>))
        .route(
            "/admin/v1/memories/{id}",
            get(read::<Au, S>)
                .put(update::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<MemoryAdminError> for AdminError {
    fn from(error: MemoryAdminError) -> AdminError {
        match error {
            MemoryAdminError::NotFound => AdminError::not_found(),
            MemoryAdminError::Forbidden => AdminError::forbidden(),
            MemoryAdminError::VersionConflict => AdminError::version_conflict(),
            MemoryAdminError::EmptyUpdate => {
                AdminError::bad_request("an update needs a `value` or `metadata`")
            }
            MemoryAdminError::TooLarge => AdminError::new(
                http::StatusCode::PAYLOAD_TOO_LARGE,
                "memory_too_large",
                "the value or metadata is larger than allowed",
            ),
            MemoryAdminError::KekRotating => AdminError::kek_rotating(),
            MemoryAdminError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// A memory of the administrator's view; `value` is absent in a listing and for a read-only role.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct MemoryAdminView {
    pub id: String,
    pub org_id: String,
    pub key: String,
    pub value: Option<String>,
    #[schema(value_type = Object, nullable)]
    pub metadata: Value,
    pub user_id: Option<String>,
    pub team_id: Option<String>,
    pub created_by_user_id: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

fn memory_json(memory: &AdminMemory) -> Value {
    shape(&MemoryAdminView {
        id: memory.id.to_string(),
        org_id: memory.org.to_string(),
        key: memory.key.clone(),
        value: memory.value.as_ref().map(|value| value.expose().to_owned()),
        metadata: memory.metadata.clone(),
        user_id: memory.user.map(|user| user.to_string()),
        team_id: memory.team.map(|team| team.to_string()),
        created_by_user_id: memory.created_by.map(|user| user.to_string()),
        created_at: memory.created_at.to_string(),
        updated_at: memory.updated_at.to_string(),
        version: memory.version,
    })
}

fn double_option<'de, D>(deserializer: D) -> Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(deserializer).map(Some)
}

/// The body of an edit: `metadata: null` clears the metadata, absent keeps it.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MemoryAdminBody {
    #[serde(default)]
    value: Option<String>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<Object>, nullable)]
    metadata: Option<Value>,
}

async fn list<Au: AdminAuthority, S: MemoryAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let after = page
        .cursor
        .as_deref()
        .map(|cursor| {
            cursor
                .parse::<MemoryId>()
                .map_err(|_| AdminError::bad_request("`cursor` is not valid"))
        })
        .transpose()?;
    let filter = MemoryAdminFilter {
        org: query_param::<OrgId>(&query, "org_id")?,
        user: query_param::<UserId>(&query, "user_id")?,
        team: query_param::<TeamId>(&query, "team_id")?,
        key_prefix: query_param::<String>(&query, "key_prefix")?,
    };
    let limit = u64::try_from(page.limit).unwrap_or(u64::MAX);
    let mut rows = st
        .service
        .list(&caller.actor, filter, after, limit.saturating_add(1))
        .await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next = if more {
        rows.last().map(|row| row.id.to_string())
    } else {
        None
    };
    Ok(ok(&page_reply(
        rows.iter().map(memory_json).collect(),
        next,
    )))
}

async fn read<Au: AdminAuthority, S: MemoryAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: MemoryId = path_id(&id)?;
    let memory = st.service.get(&caller.actor, id).await?;
    Ok(ok(&memory_json(&memory)))
}

async fn update<Au: AdminAuthority, S: MemoryAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: MemoryId = path_id(&id)?;
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: MemoryAdminBody = json_body(&parts.headers, body).await?;
    let memory = st
        .service
        .update(
            &caller.actor,
            id,
            version,
            AdminMemoryEdit {
                value: body.value,
                metadata: body.metadata,
            },
        )
        .await?;
    Ok(ok(&memory_json(&memory)))
}

async fn remove<Au: AdminAuthority, S: MemoryAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: MemoryId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}
