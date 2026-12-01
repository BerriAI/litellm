//! The MCP management routes of the server (design §8.10.5, §8.10.15, plan P7 Task 40): live
//! session management over the Redis session records, and the network introspection endpoint.
//! Both sit behind the administration authentication of the identity side.

use std::sync::Arc;

use axum::Router;
use ipnet::IpNet;
use litellm_api_http::admin::mcp_network::{self, InternalRanges};
use litellm_api_http::admin::{
    mcp_catalog, mcp_servers, mcp_sessions, mcp_settings, mcp_toolsets, tools,
};
use litellm_app::UlidGen;
use litellm_app::mcp::access::GrantService;
use litellm_app::mcp::permissions::{PermissionService, ToolPriceService};
use litellm_app::mcp::servers::ServerService;
use litellm_app::mcp::sessions::SessionAdminService;
use litellm_app::mcp::settings::SettingsService;
use litellm_app::mcp::tool_registry::ToolRegistryService;
use litellm_app::mcp::toolsets::ToolsetService;
use litellm_domain::mcp::exposure::{AllowedClient, ClientAllowlist};
use litellm_infra_mcp::InstanceRevoker;
use litellm_infra_postgres::mcp_catalog::PgMcpCatalogRepo;
use litellm_infra_postgres::mcp_directory::PgMcpDirectory;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo;
use litellm_infra_postgres::mcp_toolsets::PgMcpToolsetRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_redis::{
    KeySpace, McpRedisConfig, RedisClient, RedisMcpEvents, RedisMcpSessions,
};
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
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

/// The MCP management routes. `/admin/v1/access-groups` is not among them: the tenancy router owns
/// that path (one router per route), and `mcp_catalog::access_groups_router` stays unmounted until
/// the two access group surfaces are merged (integration notes, semantic conflict 1).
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
    let admin = SessionAdminService::new(sessions.clone(), PgMcpDirectory::new(pools));
    let admin = match revoker(cfg, identity, redis, keys, sessions) {
        Some(revoker) => admin.with_revoker(revoker),
        None => admin,
    };
    let repo = || PgMcpCatalogRepo::new(pools);
    let auth = || identity.admin_auth();
    let edge = || identity.edge();
    mcp_sessions::router(auth(), Arc::new(admin), edge())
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
        .merge(mcp_settings::sections_router(
            auth(),
            Arc::new(
                SettingsService::new(PgMcpSettingsRepo::new(pools), UlidGen)
                    .with_bootstrap_allowlist(bootstrap_allowlist(cfg)),
            ),
            edge(),
        ))
        .merge(mcp_catalog::grants_router(
            auth(),
            Arc::new(GrantService::new(repo(), UlidGen)),
            edge(),
        ))
        .merge(mcp_catalog::permissions_router(
            auth(),
            Arc::new(PermissionService::new(repo(), repo(), UlidGen)),
            edge(),
        ))
        .merge(mcp_catalog::tool_prices_router(
            auth(),
            Arc::new(ToolPriceService::new(repo(), UlidGen)),
            edge(),
        ))
        .merge(tools::router(
            auth(),
            Arc::new(ToolRegistryService::new(repo(), repo(), UlidGen)),
            edge(),
        ))
}

/// The platform client allowlist the bootstrap configuration names, until a stored setting
/// replaces it.
pub(crate) fn bootstrap_allowlist(cfg: &McpSection) -> ClientAllowlist {
    ClientAllowlist {
        enabled: !cfg.allowed_clients.is_empty(),
        allowed: cfg
            .allowed_clients
            .iter()
            .map(|client| AllowedClient {
                alias: client.clone(),
                value: client.clone(),
            })
            .collect(),
    }
}

/// Closes the streams of a terminated session on the instance that holds them. Without the event
/// key the termination still marks the record, and the holder closes at its next epoch check.
fn revoker(
    cfg: &McpSection,
    identity: &Identity,
    redis: &RedisClient,
    keys: &KeySpace,
    sessions: RedisMcpSessions,
) -> Option<Arc<InstanceRevoker<RedisMcpSessions, RedisMcpEvents>>> {
    let ring = match identity.subkeys().subkeys(SubkeyPurpose::McpEventTag) {
        Ok(ring) => ring,
        Err(error) => {
            tracing::error!(%error, "mcp_session_revoker_key_unavailable");
            return None;
        }
    };
    let tag_key = **ring.first()?;
    let events = RedisMcpEvents::new(redis.clone(), keys.clone(), redis_config(cfg), tag_key);
    Some(Arc::new(InstanceRevoker::new(
        Arc::new(sessions),
        Arc::new(events),
    )))
}
