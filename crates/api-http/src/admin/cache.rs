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
use serde_json::json;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{no_content, ok, parsed};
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
    Ok(ok(&json!({"status": "ok", "latency_us": latency_us})))
}

async fn info<Au: AdminAuthority, S: CacheFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let info = st.service.info(&caller.actor).await?;
    Ok(ok(&json!({
        "keyspace_keys": info.keyspace_keys,
        "used_memory_bytes": info.used_memory_bytes,
        "keyspace_hits": info.keyspace_hits,
        "keyspace_misses": info.keyspace_misses,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteBody {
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FlushBody {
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
    Ok(ok(&json!({
        "namespace": reply.namespace,
        "removed": reply.removed,
        "replayed": replayed,
    })))
}
