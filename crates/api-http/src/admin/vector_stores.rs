//! `/admin/v1/vector-stores` (design §8.11.7): the managed vector stores of the caller's visible
//! scope, one store's metadata, and deletion. A store shows its gateway row only; file contents,
//! provider ids and credentials never appear. Registering an external index has no route.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::resources::vector_store_admin::{VectorStoreAdminFlows, VectorStoreAdminView};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page};
use super::{no_content, ok, page_reply, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: VectorStoreAdminFlows,
{
    Router::new()
        .route("/admin/v1/vector-stores", get(list::<Au, S>))
        .route(
            "/admin/v1/vector-stores/{id}",
            get(read::<Au, S>).delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// A managed vector store as the management API shows it.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct VectorStoreView {
    pub id: String,
    pub name: Option<String>,
    pub state: String,
    pub org_id: String,
    pub team_id: String,
    pub owner_user_id: Option<String>,
    pub owner_service_account_id: Option<String>,
    pub placement: Vec<String>,
    pub bytes: Option<u64>,
    pub created_at: String,
    pub expires_at: Option<String>,
    pub version: u64,
}

fn store_view(store: &VectorStoreAdminView) -> VectorStoreView {
    VectorStoreView {
        id: store.id.clone(),
        name: store.name.clone(),
        state: store.state.to_owned(),
        org_id: store.org.to_string(),
        team_id: store.team.to_string(),
        owner_user_id: store.owner_user.map(|user| user.to_string()),
        owner_service_account_id: store
            .owner_service_account
            .map(|account| account.to_string()),
        placement: store.placement.iter().map(ToString::to_string).collect(),
        bytes: store.bytes,
        created_at: store.created_at.to_string(),
        expires_at: store.expires_at.map(|at| at.to_string()),
        version: store.version,
    }
}

async fn list<Au: AdminAuthority, S: VectorStoreAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let limit = u32::try_from(page.limit).unwrap_or(u32::MAX);
    let stores = st
        .service
        .list(&caller.actor, page.cursor.as_deref(), limit)
        .await?;
    let items = stores
        .items
        .iter()
        .map(|store| shape(&store_view(store)))
        .collect();
    Ok(ok(&page_reply(items, stores.next)))
}

async fn read<Au: AdminAuthority, S: VectorStoreAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let store = st.service.get(&caller.actor, &id).await?;
    Ok(ok(&shape(&store_view(&store))))
}

async fn remove<Au: AdminAuthority, S: VectorStoreAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.delete(&caller.actor, &id).await?;
    Ok(no_content())
}
