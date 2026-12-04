//! The reference routes of the public catalog (design §8.23.17): `/public/providers`,
//! `/public/providers/fields`, `/public/endpoints`, `/public/agents/fields`,
//! `/public/litellm_model_cost_map`, `/public/litellm_blog_posts`, `/public/autorouter_presets` and
//! `/public/complexity_router/{scorer_defaults,fuse_presets}`. They take the limiter and the switch
//! of the model hub: no authentication, a limit per client address, `404` while the hub settings
//! keep the catalog off, and a short `Cache-Control`.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use http::request::Parts;
use litellm_app::admin::model_hub::HubError;
use litellm_app::admin::public_catalog::PublicCatalogFlows;
use serde_json::Value;

use crate::mcp::public::IpLimiter;
use crate::model_hub::{HubState, admitted, cacheable, failure};
use crate::session::{PublicEdge, error_reply, form_pairs, json_reply, only};

pub fn router<S: PublicCatalogFlows>(
    service: Arc<S>,
    limiter: Arc<IpLimiter>,
    edge: PublicEdge,
) -> Router {
    Router::new()
        .route("/public/providers", get(providers::<S>))
        .route("/public/providers/fields", get(provider_fields::<S>))
        .route("/public/endpoints", get(endpoints::<S>))
        .route("/public/agents/fields", get(agent_fields::<S>))
        .route("/public/litellm_model_cost_map", get(cost_map::<S>))
        .route("/public/litellm_blog_posts", get(blog_posts::<S>))
        .route("/public/autorouter_presets", get(autorouter_presets::<S>))
        .route(
            "/public/complexity_router/scorer_defaults",
            get(scorer_defaults::<S>),
        )
        .route(
            "/public/complexity_router/fuse_presets",
            get(fuse_presets::<S>),
        )
        .with_state(HubState {
            service,
            limiter,
            edge,
        })
}

/// The reply of a document: admitted, then the document or the refusal.
fn document(admission: Result<(), Box<Response>>, answer: Result<Value, HubError>) -> Response {
    if let Err(refused) = admission {
        return *refused;
    }
    match answer {
        Ok(body) => cacheable(json_reply(StatusCode::OK, &body)),
        Err(error) => failure(error),
    }
}

macro_rules! document_route {
    ($(#[$meta:meta])* $name:ident, $method:ident) => {
        $(#[$meta])*
        async fn $name<S: PublicCatalogFlows>(
            State(st): State<HubState<S>>,
            parts: Parts,
        ) -> Response {
            let admission = admitted(&st, &parts);
            let answer = if admission.is_ok() {
                st.service.$method().await
            } else {
                Err(HubError::Disabled)
            };
            document(admission, answer)
        }
    };
}

document_route!(
    #[utoipa::path(get, path = "/public/providers", tag = "console", operation_id = "public_providers", responses((status = 200, body = Vec<String>), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    providers,
    providers
);
document_route!(
    #[utoipa::path(get, path = "/public/providers/fields", tag = "console", operation_id = "public_provider_fields", responses((status = 200, body = Vec<Object>), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    provider_fields,
    provider_fields
);
document_route!(
    #[utoipa::path(get, path = "/public/endpoints", tag = "console", operation_id = "public_endpoints", responses((status = 200, body = Object), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    endpoints,
    endpoints
);
document_route!(
    #[utoipa::path(get, path = "/public/agents/fields", tag = "console", operation_id = "public_agent_fields", responses((status = 200, body = Vec<Object>), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    agent_fields,
    agent_fields
);
document_route!(
    #[utoipa::path(get, path = "/public/litellm_blog_posts", tag = "console", operation_id = "public_blog_posts", responses((status = 200, body = Object), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    blog_posts,
    blog_posts
);
document_route!(
    #[utoipa::path(get, path = "/public/autorouter_presets", tag = "console", operation_id = "public_autorouter_presets", responses((status = 200, body = Object), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    autorouter_presets,
    autorouter_presets
);
document_route!(
    #[utoipa::path(get, path = "/public/complexity_router/scorer_defaults", tag = "console", operation_id = "public_complexity_scorer_defaults", responses((status = 200, body = Object), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    scorer_defaults,
    scorer_defaults
);
document_route!(
    #[utoipa::path(get, path = "/public/complexity_router/fuse_presets", tag = "console", operation_id = "public_complexity_fuse_presets", responses((status = 200, body = Object), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
    fuse_presets,
    fuse_presets
);

/// `?catalog_only=true` leaves the gateway's price overrides out; `false` or no value is the
/// table with them. Any other query is refused, since a parameter that is silently ignored would
/// serve the caller something they did not ask for.
#[utoipa::path(get, path = "/public/litellm_model_cost_map", tag = "console", operation_id = "public_cost_map", params(("catalog_only" = Option<bool>, Query, description = "true: the catalog as loaded, without the gateway's price overrides")), responses((status = 200, body = Object), (status = 400, body = crate::session::CodeReply), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
async fn cost_map<S: PublicCatalogFlows>(State(st): State<HubState<S>>, parts: Parts) -> Response {
    if let Err(refused) = admitted(&st, &parts) {
        return *refused;
    }
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    let catalog_only = match (pairs.as_slice(), only(&pairs, "catalog_only")) {
        ([], _) => false,
        ([(name, _)], Some("true")) if name == "catalog_only" => true,
        ([(name, _)], Some("false")) if name == "catalog_only" => false,
        _ => return error_reply(StatusCode::BAD_REQUEST, "invalid_query"),
    };
    // The shared document is serialized as it is; it is several megabytes and is not copied.
    match st.service.cost_map(catalog_only).await {
        Ok(table) => cacheable(json_reply(StatusCode::OK, &table)),
        Err(error) => failure(error),
    }
}
