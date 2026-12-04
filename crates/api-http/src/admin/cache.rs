//! `/admin/v1/cache/*` (design §8.23.26; plan P10 Task 23): cache reachability and statistics for
//! platform roles, removal of one entry and retirement of one namespace for platform
//! administrators. `cache/settings` and `coordination_redis/settings` have no write route: the
//! bootstrap configuration replaces them (design §8.11.9).

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::cache::{CacheFlows, parse_cache_key};
use litellm_domain::ids::TeamId;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{count, no_content, ok, parsed, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: CacheFlows,
{
    Router::new()
        .route("/admin/v1/cache/ping", get(ping::<Au, S>))
        .route("/admin/v1/cache/info", get(info::<Au, S>))
        .route("/admin/v1/cache/keys:delete", post(delete_key::<Au, S>))
        .route("/admin/v1/cache/flush", post(flush::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

async fn ping<Au: AdminAuthority, S: CacheFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let latency_us = st.service.ping(&caller.actor).await?;
    Ok(ok(&shape(&CachePingReply {
        status: "ok".to_owned(),
        latency_us: count(latency_us),
    })))
}

async fn info<Au: AdminAuthority, S: CacheFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let info = st.service.info(&caller.actor).await?;
    Ok(ok(&shape(&CacheInfoReply {
        keyspace_keys: count(info.keyspace_keys),
        used_memory_bytes: count(info.used_memory_bytes),
        keyspace_hits: count(info.keyspace_hits),
        keyspace_misses: count(info.keyspace_misses),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeleteBody {
    cache_key: String,
}

async fn delete_key<Au: AdminAuthority, S: CacheFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: DeleteBody = json_body(&parts.headers, body).await?;
    let key = parse_cache_key(&body.cache_key)?;
    st.service.delete_key(&caller.actor, key).await?;
    Ok(no_content())
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct FlushBody {
    namespace: String,
}

async fn flush<Au: AdminAuthority, S: CacheFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: FlushBody = json_body(&parts.headers, body).await?;
    let namespace: TeamId = parsed(&body.namespace, "namespace")?;
    let (reply, replayed) = st
        .service
        .flush(&caller.actor, namespace, idem.0.as_deref())
        .await?;
    Ok(ok(&shape(&CacheFlushReply {
        namespace: shape(&reply.namespace),
        removed: count(reply.removed),
        replayed,
    })))
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CachePingReply {
    pub status: String,
    pub latency_us: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CacheInfoReply {
    pub keyspace_keys: u64,
    pub used_memory_bytes: u64,
    pub keyspace_hits: u64,
    pub keyspace_misses: u64,
}

/// What a flush of a team's cache namespace removed; `replayed` is true for a retry.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CacheFlushReply {
    #[schema(value_type = String)]
    pub namespace: Value,
    pub removed: u64,
    pub replayed: bool,
}
