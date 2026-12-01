//! `POST /admin/v1/bootstrap` (design §8.1; plan D40): the master key creates the first platform
//! administrator and sets their password. The master key is read from the key headers like any
//! credential; it opens this route and, once the gateway is initialized, nothing else here.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::post;
use litellm_app::auth::AuthError;
use litellm_app::auth::bootstrap::BootstrapFlows;
use litellm_util::secret::SecretValue;
use serde::Deserialize;

use super::error::AdminError;
use super::extract::json_body;
use super::{created, shape};
use crate::auth::credentials;
use crate::session::{PublicEdge, Surface, public_context};

const ROUTE: &str = "/admin/v1/bootstrap";

pub fn router<B: BootstrapFlows>(service: Arc<B>, edge: PublicEdge) -> Router {
    Router::new()
        .route(ROUTE, post(bootstrap::<B>))
        .with_state(Surface { service, edge })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct BootstrapBody {
    email: String,
    #[schema(value_type = String)]
    password: SecretValue,
}

async fn bootstrap<B: BootstrapFlows>(
    State(st): State<Surface<B>>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let ctx = match public_context(&parts, &st.edge, ROUTE) {
        Ok(ctx) => ctx,
        Err(refused) => return Ok(*refused),
    };
    let master = credentials(&parts.headers)?.ok_or(AuthError::Unauthenticated)?;
    let body: BootstrapBody = json_body(&parts.headers, body).await?;
    let user = st
        .service
        .bootstrap(master.token(), &body.email, &body.password, ctx.client_ip)
        .await?;
    Ok(created(&shape(&BootstrapReply {
        user_id: user.to_string(),
    })))
}

/// The first platform administrator that the call created.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct BootstrapReply {
    pub user_id: String,
}
