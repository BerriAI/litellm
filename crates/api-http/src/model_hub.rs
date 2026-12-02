//! The public model catalog (design §8.23.17): `GET /public/model_hub` and
//! `GET /public/model_hub/info`. Neither needs authentication; both are limited per client address
//! and answer `404` while the hub settings keep the catalog off, so a gateway that does not publish
//! one is indistinguishable from one without the route. A group shows its name, the providers of
//! its enabled deployments and its latest probe status; the application layer never hands over an
//! endpoint, credential, price or limit, so none can leak through here.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use http::header::CACHE_CONTROL;
use http::request::Parts;
use http::{HeaderValue, StatusCode};
use litellm_app::admin::model_hub::{HubError, PublicModelHubFlows};
use litellm_ports::admin::PublicModelGroup;
use serde::Serialize;

use crate::admin::shape;
use crate::mcp::public::{IpLimiter, admit_public};
use crate::session::{PublicEdge, error_reply, json_reply};

/// How long a shared cache may keep a catalog answer: short, so that taking a group off the
/// catalog reaches readers soon.
const CATALOG_MAX_AGE: &str = "public, max-age=30";

/// The latest probe of a group.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubHealthView {
    pub status: String,
    /// RFC 3339.
    pub checked_at: String,
}

/// A model group of the public catalog.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubGroupView {
    pub model_group: String,
    pub providers: Vec<String>,
    pub health: Option<ModelHubHealthView>,
}

/// The public catalog: the global model groups marked public.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubReply {
    pub items: Vec<ModelHubGroupView>,
}

/// The hub's introduction and links.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubInfoReply {
    pub introduction: Option<String>,
    pub useful_links: Vec<String>,
}

struct HubState<S> {
    service: Arc<S>,
    limiter: Arc<IpLimiter>,
    edge: PublicEdge,
}

impl<S> Clone for HubState<S> {
    fn clone(&self) -> Self {
        HubState {
            service: Arc::clone(&self.service),
            limiter: Arc::clone(&self.limiter),
            edge: self.edge.clone(),
        }
    }
}

pub fn router<S: PublicModelHubFlows>(
    service: Arc<S>,
    limiter: Arc<IpLimiter>,
    edge: PublicEdge,
) -> Router {
    Router::new()
        .route("/public/model_hub", get(catalog::<S>))
        .route("/public/model_hub/info", get(info::<S>))
        .with_state(HubState {
            service,
            limiter,
            edge,
        })
}

fn group_view(group: PublicModelGroup) -> ModelHubGroupView {
    ModelHubGroupView {
        model_group: group.name,
        providers: group.providers,
        health: group.health.map(|health| ModelHubHealthView {
            status: health.status,
            checked_at: health.checked_at.to_string(),
        }),
    }
}

fn failure(error: HubError) -> Response {
    match error {
        HubError::Disabled => error_reply(StatusCode::NOT_FOUND, "not_found"),
        HubError::Unavailable => {
            error_reply(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable")
        }
    }
}

fn cacheable(mut reply: Response) -> Response {
    reply
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static(CATALOG_MAX_AGE));
    reply
}

#[utoipa::path(get, path = "/public/model_hub", tag = "console", operation_id = "public_model_hub", responses((status = 200, body = ModelHubReply), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
async fn catalog<S: PublicModelHubFlows>(State(st): State<HubState<S>>, parts: Parts) -> Response {
    if let Err(refused) = admit_public(&parts, &st.edge, &st.limiter) {
        return refused;
    }
    match st.service.groups().await {
        Ok(groups) => cacheable(json_reply(
            StatusCode::OK,
            &shape(&ModelHubReply {
                items: groups.into_iter().map(group_view).collect(),
            }),
        )),
        Err(error) => failure(error),
    }
}

#[utoipa::path(get, path = "/public/model_hub/info", tag = "console", operation_id = "public_model_hub_info", responses((status = 200, body = ModelHubInfoReply), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
async fn info<S: PublicModelHubFlows>(State(st): State<HubState<S>>, parts: Parts) -> Response {
    if let Err(refused) = admit_public(&parts, &st.edge, &st.limiter) {
        return refused;
    }
    match st.service.info().await {
        Ok(info) => cacheable(json_reply(
            StatusCode::OK,
            &shape(&ModelHubInfoReply {
                introduction: info.introduction,
                useful_links: info.useful_links,
            }),
        )),
        Err(error) => failure(error),
    }
}
