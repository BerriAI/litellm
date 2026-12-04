//! The public skill hub (design §8.23.17): `GET /public/skill_hub`, the enabled global Claude Code
//! plugins. It needs no authentication; it is limited per client address through the shared
//! `admit_public` and answers `404` while the hub settings keep the hub off, so a gateway that does
//! not publish one is indistinguishable from one without the route. Only global plugins appear
//! (never an organization's private one), and only their name, version, description and source.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use http::header::CACHE_CONTROL;
use http::request::Parts;
use http::{HeaderValue, StatusCode};
use litellm_app::platform::claude_code_marketplace::ClaudeCodePlugin;
use litellm_app::platform::claude_code_marketplace::{PublicSkillHubFlows, SkillHubError};
use serde::Serialize;
use serde_json::Value;

use crate::admin::shape;
use crate::mcp::public::{IpLimiter, admit_public};
use crate::session::{PublicEdge, error_reply, json_reply};

/// How long a shared cache may keep the hub: short, so that disabling a plugin reaches readers soon.
const HUB_MAX_AGE: &str = "public, max-age=30";

/// A plugin of the public hub.
#[derive(Serialize, utoipa::ToSchema)]
pub struct SkillHubPluginView {
    pub name: String,
    pub version: Option<String>,
    pub description: Option<String>,
    #[schema(value_type = Object, nullable)]
    pub source: Value,
}

/// The public hub: the enabled global plugins.
#[derive(Serialize, utoipa::ToSchema)]
pub struct SkillHubReply {
    pub plugins: Vec<SkillHubPluginView>,
}

pub(crate) struct HubState<S> {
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

pub fn router<S: PublicSkillHubFlows>(
    service: Arc<S>,
    limiter: Arc<IpLimiter>,
    edge: PublicEdge,
) -> Router {
    Router::new()
        .route("/public/skill_hub", get(hub::<S>))
        .with_state(HubState {
            service,
            limiter,
            edge,
        })
}

fn plugin_view(plugin: ClaudeCodePlugin) -> SkillHubPluginView {
    SkillHubPluginView {
        source: plugin
            .manifest
            .get("source")
            .cloned()
            .unwrap_or(Value::Null),
        name: plugin.name,
        version: plugin.plugin_version,
        description: plugin.description,
    }
}

fn failure(error: SkillHubError) -> Response {
    match error {
        SkillHubError::Disabled => error_reply(StatusCode::NOT_FOUND, "not_found"),
        SkillHubError::Unavailable => {
            error_reply(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable")
        }
    }
}

#[utoipa::path(get, path = "/public/skill_hub", tag = "console", operation_id = "public_skill_hub", responses((status = 200, body = SkillHubReply), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
pub(crate) async fn hub<S: PublicSkillHubFlows>(
    State(st): State<HubState<S>>,
    parts: Parts,
) -> Response {
    if let Err(refused) = admit_public(&parts, &st.edge, &st.limiter) {
        return *refused;
    }
    match st.service.plugins().await {
        Ok(plugins) => {
            let mut reply = json_reply(
                StatusCode::OK,
                &shape(&SkillHubReply {
                    plugins: plugins.into_iter().map(plugin_view).collect(),
                }),
            );
            reply
                .headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static(HUB_MAX_AGE));
            reply
        }
        Err(error) => failure(error),
    }
}
