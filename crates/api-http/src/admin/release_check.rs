//! `GET /admin/v1/system/latest-release` (design §8.23.17, ruling 53): the newest stable release
//! for the console's update banner. Any authenticated admin caller reads it; the content is public
//! release information. While the check is off, unconfigured or its feed is unavailable the reply
//! is `{"release": null}`.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use litellm_app::admin::release_check::ReleaseCheckFlows;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ReleaseCheckFlows,
{
    Router::new()
        .route(
            "/admin/v1/system/latest-release",
            get(latest_release::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

async fn latest_release<Au: AdminAuthority, S: ReleaseCheckFlows>(
    State(st): State<Group<Au, S>>,
    _caller: AdminCaller,
) -> Result<Response, AdminError> {
    let release = st.service.latest_release().await?;
    Ok(ok(&shape(&LatestReleaseReply {
        release: shape(&release),
    })))
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LatestReleaseReply {
    #[schema(value_type = Option<LatestReleaseView>)]
    pub release: Value,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LatestReleaseView {
    pub version: String,
    pub new_features: u64,
    pub bug_fixes: u64,
    pub other_updates: u64,
    pub release_url: String,
}
