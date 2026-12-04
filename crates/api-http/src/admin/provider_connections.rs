//! `/admin/v1/me/provider-connections` (design §8.11.1, A.3.11; plan P10 Task 14): the calling
//! user's own provider connections. A reply never carries a token; `start` hands out the code
//! to type at the provider and the sealed handle `poll` needs.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::provider_connections::ProviderConnectionFlows;
use litellm_util::secret::SecretValue;
use serde::Deserialize;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::{count, no_content, ok, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ProviderConnectionFlows,
{
    Router::new()
        .route("/admin/v1/me/provider-connections", get(list::<Au, S>))
        .route(
            "/admin/v1/me/provider-connections/{credential_name}",
            axum::routing::delete(remove::<Au, S>),
        )
        .route(
            "/admin/v1/me/provider-connections/{credential_name}/start",
            post(start::<Au, S>),
        )
        .route(
            "/admin/v1/me/provider-connections/{credential_name}/poll",
            post(poll::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

async fn list<Au: AdminAuthority, S: ProviderConnectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let items = st.service.list(&caller.actor).await?;
    Ok(ok(&shape(&ProviderConnectionsReply {
        items: items
            .iter()
            .map(|c| ProviderConnectionView {
                credential_name: c.credential_name.clone(),
                provider: c.provider.clone(),
                connected: c.connected,
                github_login: c.github_login.clone(),
                connected_at: c.connected_at.map(|at| at.to_string()),
            })
            .collect(),
    })))
}

async fn start<Au: AdminAuthority, S: ProviderConnectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(name): Path<String>,
) -> Result<Response, AdminError> {
    let reply = st.service.start(&caller.actor, &name).await?;
    Ok(ok(&shape(&ProviderConnectionStart {
        user_code: reply.user_code.clone(),
        verification_uri: reply.verification_uri.clone(),
        expires_in: count(reply.expires_in),
        interval: count(reply.interval),
        flow_handle: reply.flow_handle.expose().to_owned(),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct PollBody {
    #[schema(value_type = String)]
    flow_handle: SecretValue,
}

async fn poll<Au: AdminAuthority, S: ProviderConnectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(name): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: PollBody = json_body(&parts.headers, body).await?;
    let state = st
        .service
        .poll(&caller.actor, &name, &body.flow_handle)
        .await?;
    Ok(ok(&shape(&ProviderConnectionPoll {
        status: state.name().to_owned(),
    })))
}

async fn remove<Au: AdminAuthority, S: ProviderConnectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(name): Path<String>,
) -> Result<Response, AdminError> {
    st.service.delete(&caller.actor, &name).await?;
    Ok(no_content())
}

/// The caller's connection to a provider that signs in per user.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ProviderConnectionView {
    pub credential_name: String,
    pub provider: String,
    pub connected: bool,
    pub github_login: Option<String>,
    pub connected_at: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ProviderConnectionsReply {
    pub items: Vec<ProviderConnectionView>,
}

/// The device-flow start: what the user enters at `verification_uri`, and the handle that `poll`
/// takes back.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ProviderConnectionStart {
    pub user_code: String,
    pub verification_uri: String,
    pub expires_in: u64,
    pub interval: u64,
    pub flow_handle: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ProviderConnectionPoll {
    pub status: String,
}
