//! `GET /claude-code/marketplace.json` (design §8.23.16): the Claude Code plugin catalog. An
//! anonymous reader sees the enabled global plugins. A key (in a header, or in `?key=`) adds its
//! organization's enabled private plugins and the disabled ones a grant names for it, restricted by
//! the `allowed_plugins` lists of its key, project and team. Where the platform or the key's
//! organization requires authentication, an anonymous reader and a key in the URL get `401` with
//! `WWW-Authenticate: Bearer`. The gateway lists metadata and source references only; it fetches
//! nothing from a plugin source. The `?key=` value is never logged or echoed.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{ConnectInfo, State};
use axum::response::Response;
use axum::routing::get;
use http::request::Parts;
use http::{HeaderValue, StatusCode, header};
use litellm_app::auth::{Credentials, Principal};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::claude_code_marketplace::{ClaudeCodePlugin, MarketplaceReader};
use litellm_app::platform::claude_code_marketplace::{
    KeySource, MarketplaceError, MarketplaceFlows,
};
use litellm_domain::platform::marketplace::marketplace_entry;
use litellm_util::secret::SecretValue;
use serde::Serialize;
use serde_json::Value;

use crate::admin::shape;
use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::mcp::public::{IpLimiter, admit_public};
use crate::session::{PublicEdge, error_reply, form_pairs, json_reply, only};

const PATH: &str = "/claude-code/marketplace.json";
const MARKETPLACE_NAME: &str = "litellm";
const ANONYMOUS_MAX_AGE: &str = "public, max-age=30";

pub struct MarketplaceApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
    pub limiter: Arc<IpLimiter>,
    pub edge: PublicEdge,
}

pub fn router<A, S>(api: MarketplaceApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: MarketplaceFlows,
{
    Router::new()
        .route(PATH, get(catalog::<A, S>))
        .with_state(Arc::new(api))
}

/// The marketplace document: a name, its owner and the plugin entries.
#[derive(Serialize, utoipa::ToSchema)]
pub struct MarketplaceOwner {
    pub name: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct MarketplaceReply {
    pub name: String,
    pub owner: MarketplaceOwner,
    #[schema(value_type = Vec<Object>)]
    pub plugins: Vec<Value>,
}

fn unauthorized() -> Response {
    let mut reply = error_reply(StatusCode::UNAUTHORIZED, "unauthorized");
    reply
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    reply
}

fn failure(error: MarketplaceError) -> Response {
    match error {
        MarketplaceError::AuthRequired => unauthorized(),
        MarketplaceError::Unavailable => {
            error_reply(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable")
        }
    }
}

fn document(plugins: Vec<ClaudeCodePlugin>, cache: &'static str) -> Response {
    let entries = plugins
        .iter()
        .filter_map(|plugin| {
            marketplace_entry(
                &plugin.name,
                plugin.plugin_version.as_deref(),
                plugin.description.as_deref(),
                &plugin.manifest,
            )
        })
        .collect();
    let mut reply = json_reply(
        StatusCode::OK,
        &shape(&MarketplaceReply {
            name: MARKETPLACE_NAME.to_owned(),
            owner: MarketplaceOwner {
                name: "LiteLLM".to_owned(),
            },
            plugins: entries,
        }),
    );
    reply
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    reply
}

/// The key of the request and where it came from: a credential header first, else `?key=`.
fn presented(parts: &Parts) -> Result<Option<(Credentials, KeySource)>, Box<Response>> {
    let refused = |error: AppError| Box::new(fail(&error, ErrorProtocol::OpenAi));
    if let Some(creds) = credentials(&parts.headers).map_err(|error| refused(error.into()))? {
        return Ok(Some((creds, KeySource::Header)));
    }
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    Ok(only(&pairs, "key")
        .filter(|key| !key.is_empty())
        .map(|key| (Credentials::Bearer(SecretValue::new(key)), KeySource::Query)))
}

async fn authenticate<A, S>(
    api: &MarketplaceApi<A, S>,
    parts: &Parts,
    creds: &Credentials,
) -> Result<Arc<Principal>, Box<Response>>
where
    A: ApiAuthentication + 'static,
{
    let refused = |error: AppError| Box::new(fail(&error, ErrorProtocol::OpenAi));
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or_else(|| refused(AppError::Internal("the peer address is not available")))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        PATH,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    api.auth
        .authenticate_inference(Some(creds), &ctx)
        .await
        .map_err(|error| refused(error.into()))
}

#[utoipa::path(get, path = "/claude-code/marketplace.json", tag = "console", operation_id = "claude_code_marketplace", responses((status = 200, body = MarketplaceReply), (status = 401, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
pub(crate) async fn catalog<A, S>(
    State(api): State<Arc<MarketplaceApi<A, S>>>,
    parts: Parts,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: MarketplaceFlows,
{
    let sent = match presented(&parts) {
        Ok(sent) => sent,
        Err(refused) => return *refused,
    };
    let Some((creds, source)) = sent else {
        if let Err(refused) = admit_public(&parts, &api.edge, &api.limiter) {
            return *refused;
        }
        return match api.service.anonymous().await {
            Ok(plugins) => document(plugins, ANONYMOUS_MAX_AGE),
            Err(error) => failure(error),
        };
    };
    let principal = match authenticate(&api, &parts, &creds).await {
        Ok(principal) => principal,
        Err(refused) => return *refused,
    };
    let reader = MarketplaceReader {
        org: principal.org,
        team: principal.team,
        project: principal.project,
        key: principal.key,
    };
    match api.service.keyed(reader, source).await {
        Ok(plugins) => document(plugins, "private, no-store"),
        Err(error) => failure(error),
    }
}
