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
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, json_body};
use super::models::with_etag;
use super::openapi::SettingReply;
use super::{count, ok, path_id, shape};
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
        ok(&shape(&FallbacksReply {
            general: shape(&chains.generic),
            context_window: shape(&chains.context_window),
            content_policy: shape(&chains.content_policy),
            budget: shape(&chains.budget),
            version,
        })),
        version,
    )
}

fn routing_policy_reply(policy: &impl serde::Serialize, version: u64) -> Response {
    with_etag(
        ok(&shape(&RoutingPolicyReply {
            routing_policy: shape(policy),
            version,
        })),
        version,
    )
}

fn cache_policy_reply(policy: &impl serde::Serialize, version: u64) -> Response {
    with_etag(
        ok(&shape(&CachePolicyReply {
            cache_policy: shape(policy),
            version,
        })),
        version,
    )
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

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FallbackChainsBody)]
pub(crate) struct FallbackBody {
    #[serde(default)]
    general: Vec<String>,
    #[serde(default)]
    context_window: Vec<String>,
    #[serde(default)]
    content_policy: Vec<String>,
    #[serde(default)]
    budget: Vec<String>,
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
        budget: body.budget.into_iter().map(reference).collect(),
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
    Ok(routing_policy_reply(&policy, version))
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
    Ok(routing_policy_reply(&policy, new_version))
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
    Ok(cache_policy_reply(&policy, version))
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
    Ok(cache_policy_reply(&policy, new_version))
}

fn defaults_view(setting: &litellm_app::admin::settings::SettingView) -> Response {
    with_etag(
        ok(&shape(&SettingReply {
            namespace: "routing-defaults".to_owned(),
            value: setting.value.clone(),
            version: setting.version,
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
    Ok(ok(&shape(&RoutingFieldsReply {
        routing_policy: PolicyDefaults { defaults: routing },
        cache_policy: PolicyDefaults { defaults: cache },
        fallbacks: FallbackFields {
            chains: ["general", "context_window", "content_policy"]
                .map(str::to_owned)
                .to_vec(),
            max_chain_len: count(litellm_domain::admin::fallback_graph::MAX_CHAIN_LEN),
            target: "a model group id or name".to_owned(),
        },
    })))
}

/// The fallback chains of a model group, by group id or name; the response carries the version
/// as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct FallbacksReply {
    #[schema(value_type = Vec<String>)]
    pub general: Value,
    #[schema(value_type = Vec<String>)]
    pub context_window: Value,
    #[schema(value_type = Vec<String>)]
    pub content_policy: Value,
    /// The budget chain: tried when a budget on this group refuses the first admission.
    #[schema(value_type = Vec<String>)]
    pub budget: Value,
    pub version: u64,
}

/// The router settings of a model group (the domain's `RoutingPolicy` document).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RoutingPolicyReply {
    #[schema(value_type = Object)]
    pub routing_policy: Value,
    pub version: u64,
}

/// The cache settings of a model group: whether it caches and for how long, and the optional
/// semantic layer (a group without one never uses it).
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct CachePolicyBody {
    pub enabled: bool,
    pub ttl_s: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic: Option<SemanticPolicyBody>,
    /// Where the gateway puts provider prompt-cache breakpoints on requests of this group: each
    /// point is `{"location": "message", "role" or "index", "control"}`; absent means none.
    #[serde(default)]
    #[schema(value_type = Vec<Object>)]
    pub cache_control_injection_points: Vec<Value>,
    /// Place the default breakpoints (system prompt, last message) when no points are set.
    #[serde(default)]
    pub auto_cache_control: bool,
}

/// The semantic cache layer of a model group: the similarity a question must reach, in
/// thousandths (1 to 1000), and the id of the embedding model group it is embedded with.
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct SemanticPolicyBody {
    pub threshold_milli: u16,
    pub embedding_group: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CachePolicyReply {
    #[schema(value_type = CachePolicyBody)]
    pub cache_policy: Value,
    pub version: u64,
}

/// What a document holds when nothing is set.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyDefaults {
    #[schema(value_type = Object)]
    pub defaults: Value,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct FallbackFields {
    pub chains: Vec<String>,
    pub max_chain_len: u64,
    pub target: String,
}

/// The shape of the routing settings, taken from the domain types.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RoutingFieldsReply {
    pub routing_policy: PolicyDefaults,
    pub cache_policy: PolicyDefaults,
    pub fallbacks: FallbackFields,
}
