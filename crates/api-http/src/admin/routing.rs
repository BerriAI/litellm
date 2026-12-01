//! `/admin/v1/model-groups/{id}/{fallbacks,routing-policy,cache-policy}`, `/routing-defaults` and
//! `/meta/routing-fields` (design §8.23.18, §8.11.4; plan P10 Task 18). A fallback target is a
//! group id or a group name, resolved by the owner of the group being written.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::admin::routing::{FallbackDraft, GroupRef, RoutingFlows};
use litellm_domain::cache::CachePolicy;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::fallback::FallbackPolicy;
use litellm_domain::router::policy::RoutingPolicy;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, json_body};
use super::models::with_etag;
use super::{ok, path_id};
use crate::session::PublicEdge;

pub fn router<Au, R>(auth: Au, service: Arc<R>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    R: RoutingFlows,
{
    Router::new()
        .route(
            "/admin/v1/model-groups/{id}/fallbacks",
            get(read_fallbacks::<Au, R>).put(write_fallbacks::<Au, R>),
        )
        .route(
            "/admin/v1/model-groups/{id}/routing-policy",
            get(read_routing::<Au, R>).put(write_routing::<Au, R>),
        )
        .route(
            "/admin/v1/model-groups/{id}/cache-policy",
            get(read_cache::<Au, R>).put(write_cache::<Au, R>),
        )
        .route(
            "/admin/v1/routing-defaults",
            get(read_defaults::<Au, R>).put(write_defaults::<Au, R>),
        )
        .route("/admin/v1/meta/routing-fields", get(fields::<Au, R>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn fallbacks_json(chains: &FallbackPolicy, version: u64) -> Response {
    with_etag(
        ok(&json!({
            "general": chains.generic,
            "context_window": chains.context_window,
            "content_policy": chains.content_policy,
            "version": version,
        })),
        version,
    )
}

fn policy_json(
    name: &str,
    value: &impl serde::Serialize,
    version: u64,
) -> Result<Response, AdminError> {
    let value = serde_json::to_value(value)
        .map_err(|_| AdminError::internal(&"a policy did not serialize"))?;
    let mut body = serde_json::Map::new();
    body.insert(name.to_owned(), value);
    body.insert("version".to_owned(), json!(version));
    Ok(with_etag(ok(&Value::Object(body)), version))
}

async fn read_fallbacks<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let (chains, version) = st.service.fallbacks(&caller.actor, path_id(&id)?).await?;
    Ok(fallbacks_json(&chains, version))
}

/// A reference is an id when it parses as one, a group name otherwise.
fn reference(raw: String) -> GroupRef {
    raw.parse::<ModelGroupId>()
        .map_or(GroupRef::Name(raw), GroupRef::Id)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FallbackBody {
    #[serde(default)]
    general: Vec<String>,
    #[serde(default)]
    context_window: Vec<String>,
    #[serde(default)]
    content_policy: Vec<String>,
}

async fn write_fallbacks<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: FallbackBody = json_body(&parts.headers, body).await?;
    let draft = FallbackDraft {
        generic: body.general.into_iter().map(reference).collect(),
        context_window: body.context_window.into_iter().map(reference).collect(),
        content_policy: body.content_policy.into_iter().map(reference).collect(),
    };
    let (chains, new_version) = st
        .service
        .put_fallbacks(&caller.actor, path_id(&id)?, version, draft)
        .await?;
    Ok(fallbacks_json(&chains, new_version))
}

async fn read_routing<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let (policy, version) = st
        .service
        .routing_policy(&caller.actor, path_id(&id)?)
        .await?;
    policy_json("routing_policy", &policy, version)
}

async fn write_routing<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let value: Value = json_body(&parts.headers, body).await?;
    let (policy, new_version) = st
        .service
        .put_routing_policy(&caller.actor, path_id(&id)?, version, &value)
        .await?;
    policy_json("routing_policy", &policy, new_version)
}

async fn read_cache<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let (policy, version) = st
        .service
        .cache_policy(&caller.actor, path_id(&id)?)
        .await?;
    policy_json("cache_policy", &policy, version)
}

async fn write_cache<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let value: Value = json_body(&parts.headers, body).await?;
    let (policy, new_version) = st
        .service
        .put_cache_policy(&caller.actor, path_id(&id)?, version, &value)
        .await?;
    policy_json("cache_policy", &policy, new_version)
}

fn defaults_view(setting: &litellm_app::admin::settings::SettingView) -> Response {
    with_etag(
        ok(&json!({
            "namespace": "routing-defaults",
            "value": setting.value,
            "version": setting.version,
        })),
        setting.version,
    )
}

async fn read_defaults<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(defaults_view(&st.service.defaults(&caller.actor).await?))
}

async fn write_defaults<Au: AdminAuthority, R: RoutingFlows>(
    State(st): State<Group<Au, R>>,
    caller: AdminCaller,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let value: Value = json_body(&parts.headers, body).await?;
    let stored = st
        .service
        .put_defaults(&caller.actor, &value, if_match.0)
        .await?;
    Ok(defaults_view(&stored))
}

/// The shape of the routing settings, taken from the domain types: what each document holds when
/// nothing is set, and the bounds the write rules enforce.
async fn fields<Au: AdminAuthority, R: RoutingFlows>(
    State(_st): State<Group<Au, R>>,
    _caller: AdminCaller,
) -> Result<Response, AdminError> {
    let routing = serde_json::to_value(RoutingPolicy::default())
        .map_err(|_| AdminError::internal(&"the routing defaults did not serialize"))?;
    let cache = serde_json::to_value(CachePolicy::default())
        .map_err(|_| AdminError::internal(&"the cache defaults did not serialize"))?;
    Ok(ok(&json!({
        "routing_policy": {"defaults": routing},
        "cache_policy": {"defaults": cache},
        "fallbacks": {
            "chains": ["general", "context_window", "content_policy"],
            "max_chain_len": litellm_domain::admin::fallback_graph::MAX_CHAIN_LEN,
            "target": "a model group id or name",
        },
    })))
}
