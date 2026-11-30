//! The MCP management routes of the server (design §8.10.5, §8.10.15, plan P7 Task 40): live
//! session management over the Redis session records, and the network introspection endpoint.
//! Both sit behind the administration authentication of the identity side.

use std::sync::Arc;

use axum::Router;
use ipnet::IpNet;
use litellm_api_http::admin::mcp_network::{self, InternalRanges};
use litellm_api_http::admin::{mcp_servers, mcp_sessions, mcp_toolsets};
use litellm_app::UlidGen;
use litellm_app::mcp::servers::ServerService;
use litellm_app::mcp::sessions::SessionAdminService;
use litellm_app::mcp::toolsets::ToolsetService;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::mcp_toolsets::PgMcpToolsetRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_redis::{KeySpace, McpRedisConfig, RedisClient, RedisMcpSessions};
use std::time::Duration;

use crate::config::McpSection;
use crate::identity_wiring::Identity;

/// How long a live session replay waits for events before it checks the session lives.
const TAIL_BLOCK: Duration = Duration::from_secs(1);

pub(crate) struct McpAdminParts<'a> {
    pub(crate) cfg: &'a McpSection,
    pub(crate) identity: &'a Identity,
    pub(crate) pools: &'a PgPools,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
}

pub(crate) fn redis_config(cfg: &McpSection) -> McpRedisConfig {
    McpRedisConfig {
        idle_ttl: cfg.session_idle_timeout,
        replay_window: Duration::from_secs(cfg.replay_window_secs),
        max_stream_len: u64::from(cfg.replay_max_events),
        tail_block: TAIL_BLOCK,
    }
}

pub(crate) fn admin_routes(parts: McpAdminParts<'_>) -> Router {
    let McpAdminParts {
        cfg,
        identity,
        pools,
        redis,
        keys,
    } = parts;
    let sessions = RedisMcpSessions::new(redis.clone(), keys.clone(), redis_config(cfg));
    let ranges: Vec<IpNet> = cfg
        .internal_cidrs
        .iter()
        .filter_map(|cidr| cidr.parse().ok())
        .collect();
    mcp_sessions::router(
        identity.admin_auth(),
        Arc::new(SessionAdminService::new(sessions)),
        identity.edge(),
    )
    .merge(mcp_servers::router(
        identity.admin_auth(),
        Arc::new(ServerService::new(PgMcpServerRepo::new(pools), UlidGen)),
        identity.edge(),
    ))
    .merge(mcp_toolsets::router(
        identity.admin_auth(),
        Arc::new(ToolsetService::new(PgMcpToolsetRepo::new(pools), UlidGen)),
        identity.edge(),
    ))
    .merge(mcp_network::router(
        identity.admin_auth(),
        Arc::new(InternalRanges(ranges)),
        identity.edge(),
    ))
}
