//! `/admin/v1/credentials` (design §8.11.4, §8.13; plan P10 Task 17): credential metadata and the
//! write-only payload. A reply never carries a payload field: the types of the use case have none.

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::admin::credentials::{CredentialDraft, CredentialMeta, CredentialsFlows};
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, OrgId};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::models::with_etag;
use super::{created, no_content, ok, page_reply, parsed, path_id, shape, version_reply};
use crate::session::PublicEdge;

pub fn router<Au, C>(auth: Au, service: Arc<C>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    C: CredentialsFlows,
{
    Router::new()
        .route(
            "/admin/v1/credentials",
            get(list::<Au, C>).post(create::<Au, C>),
        )
        .route(
            "/admin/v1/credentials/{id}",
            get(read::<Au, C>)
                .patch(update::<Au, C>)
                .delete(remove::<Au, C>),
        )
        .route("/admin/v1/credentials/{id}/usage", get(usage::<Au, C>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

pub(crate) fn credential_json(c: &CredentialMeta) -> Value {
    shape(&CredentialView {
        id: c.id.to_string(),
        owner_org_id: c.owner_org.map(|org| org.to_string()),
        name: c.name.clone(),
        kind: c.kind.name().to_owned(),
        allowed_provider: c.allowed_provider.clone(),
        allowed_origins: c.allowed_origins.clone(),
        version: c.version,
        created_at: c.created_at.to_string(),
        updated_at: c.updated_at.to_string(),
    })
}

async fn list<Au: AdminAuthority, C: CredentialsFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after = page
        .cursor
        .as_deref()
        .map(|c| parsed::<CredentialId>(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st.service.list(&caller.actor, after, limit).await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|c| c.id.to_string())
    } else {
        None
    };
    Ok(ok(&page_reply(
        rows.iter().map(credential_json).collect(),
        next_cursor,
    )))
}

async fn read<Au: AdminAuthority, C: CredentialsFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let meta = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(with_etag(ok(&credential_json(&meta)), meta.version))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = CredentialCreateBody)]
pub(crate) struct CreateBody {
    /// Absent: a platform credential.
    owner_org_id: Option<String>,
    name: String,
    kind: String,
    /// The JSON document of the kind; accepted here and never returned.
    #[schema(value_type = Object)]
    payload: Value,
    allowed_provider: Option<String>,
    #[serde(default)]
    allowed_origins: Vec<String>,
}

async fn create<Au: AdminAuthority, C: CredentialsFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let kind = CredentialKind::from_str(&body.kind)
        .map_err(|_| AdminError::bad_request("`kind` is not a credential kind"))?;
    let draft = CredentialDraft {
        owner_org: body
            .owner_org_id
            .as_deref()
            .map(|o| parsed::<OrgId>(o, "owner_org_id"))
            .transpose()?,
        name: body.name,
        kind,
        payload: SecretValue::new(body.payload.to_string()),
        allowed_provider: body.allowed_provider,
        allowed_origins: body.allowed_origins,
    };
    let meta = st.service.create(&caller.actor, draft).await?;
    Ok(with_etag(created(&credential_json(&meta)), meta.version))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = CredentialPatchBody)]
pub(crate) struct PatchBody {
    name: Option<String>,
    /// Replaces the payload; write-only.
    #[schema(value_type = Option<Object>)]
    payload: Option<Value>,
}

/// Renames a credential or replaces its payload (one of the two per request); the reply carries
/// the new version and nothing else.
async fn update<Au: AdminAuthority, C: CredentialsFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PatchBody = json_body(&parts.headers, body).await?;
    let id: CredentialId = path_id(&id)?;
    let new_version = match (body.name, body.payload) {
        (Some(name), None) => st.service.rename(&caller.actor, id, version, &name).await?,
        (None, Some(payload)) => {
            st.service
                .update_payload(
                    &caller.actor,
                    id,
                    version,
                    SecretValue::new(payload.to_string()),
                )
                .await?
        }
        _ => {
            return Err(AdminError::bad_request(
                "send `name` or `payload`, one of the two",
            ));
        }
    };
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn remove<Au: AdminAuthority, C: CredentialsFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.delete(&caller.actor, path_id(&id)?).await?;
    Ok(no_content())
}

async fn usage<Au: AdminAuthority, C: CredentialsFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let refs = st.service.usage(&caller.actor, path_id(&id)?).await?;
    Ok(ok(&shape(&CredentialUsageReply {
        items: refs
            .iter()
            .map(|r| CredentialUsageView {
                deployment_id: r.deployment.to_string(),
                model_group_id: r.group.to_string(),
                owner_org_id: r.owner_org.map(|org| org.to_string()),
            })
            .collect(),
    })))
}

/// Credential metadata; a reply never carries the payload.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CredentialView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub kind: String,
    pub allowed_provider: Option<String>,
    pub allowed_origins: Vec<String>,
    pub version: u64,
    pub created_at: String,
    pub updated_at: String,
}

/// A deployment that uses a credential.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CredentialUsageView {
    pub deployment_id: String,
    pub model_group_id: String,
    pub owner_org_id: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CredentialUsageReply {
    pub items: Vec<CredentialUsageView>,
}
