//! `/admin/v1/oauth-clients` (design §8.11.1, ruling 137): the authorizations CLI and MCP clients
//! hold on the gateway's own authorization server (§8.10.12, tables `oauth_clients` and
//! `oauth_grants`). One item is one grant family. `oauth_clients:read/write`, scope P;M: a user
//! lists and revokes its own grants, a platform administrator any user's. A grant the caller may
//! not revoke answers 404. A reply never carries a token or a token hash.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::{delete, get};
use litellm_app::oauth::grants::{GrantSummary, OAuthClientFlows};
use litellm_domain::ids::{OAuthGrantId, UserId};
use litellm_domain::oauth::scope::OAuthScope;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{no_content, ok, path_id, query_param, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: OAuthClientFlows,
{
    Router::new()
        .route("/admin/v1/oauth-clients", get(list::<Au, S>))
        .route("/admin/v1/oauth-clients/{grant_id}", delete(revoke::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn grant_view(grant: &GrantSummary) -> OauthGrantView {
    OauthGrantView {
        id: grant.id.to_string(),
        client_id: grant.client.to_string(),
        kind: grant.kind.name().to_owned(),
        scopes: grant.scopes.iter().map(OAuthScope::wire).collect(),
        created_at: grant.created_at.to_string(),
        revoked: grant.revoked,
    }
}

/// `?user=<user id>` names whose grants to list; without it, the caller's own.
async fn list<Au: AdminAuthority, S: OAuthClientFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let user = query_param::<UserId>(&query, "user")?;
    let grants = st.service.list(&caller.actor, user).await?;
    Ok(ok(&shape(&OauthGrantsReply {
        items: grants.iter().map(grant_view).collect(),
    })))
}

async fn revoke<Au: AdminAuthority, S: OAuthClientFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let grant: OAuthGrantId = path_id(&id)?;
    st.service.revoke(&caller.actor, grant).await?;
    Ok(no_content())
}

/// One grant family: which client a user authorized, of which kind (`mcp` or `cli`), for which
/// scopes, and whether it is revoked.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct OauthGrantView {
    pub id: String,
    pub client_id: String,
    pub kind: String,
    pub scopes: Vec<String>,
    pub created_at: String,
    pub revoked: bool,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct OauthGrantsReply {
    pub items: Vec<OauthGrantView>,
}
