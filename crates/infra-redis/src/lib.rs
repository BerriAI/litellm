#![deny(warnings)]
#![forbid(unsafe_code)]
//! Redis access (§4.1): lazy connect with background reconnect, hash-tagged key space and
//! cluster-safe Lua script execution; shared deployment health (`health`); the per-scope rate
//! limiter and concurrency permits (`limiter`).

pub mod alert_windows;
pub mod background_wake;
pub mod budget_window;
pub mod cache;
pub mod cache_admin;
pub mod client;
pub mod compression_store;
pub mod config;
pub mod embedding_index;
pub mod error;
pub mod flow;
pub mod health;
pub mod keys;
pub mod limiter;
pub mod login_throttle;
pub mod manual_check_gate;
pub mod mcp;
pub mod mcp_drafts;
pub mod mcp_invalidation;
pub mod oauth_tokens;
pub mod personal_tokens;
pub mod priority_queue;
pub mod prompt_cache;
pub mod route_pins;
pub mod sandbox_cache;
pub mod script;
pub mod session_summary;
pub mod sessions;
pub mod shadow_stage;
pub mod sidecar_claims;
pub mod smart_adaptive_session;
pub mod smart_affinity;
pub mod smart_breaker;
pub mod smart_session;
pub mod token_lock;

pub use alert_windows::RedisAlertWindows;
pub use background_wake::RedisEventWake;
pub use budget_window::RedisBudgetWindow;
pub use cache::RedisCache;
pub use cache_admin::RedisCacheAdmin;
pub use client::{RedisClient, RedisStatus};
pub use compression_store::RedisOriginals;
pub use config::{RedisConfig, RedisMode, check_url};
pub use embedding_index::RedisEmbeddingIndex;
pub use error::RedisError;
pub use flow::RedisFlowStore;
pub use health::RedisHealthStore;
pub use keys::KeySpace;
pub use limiter::RedisLimiter;
pub use login_throttle::RedisLoginThrottle;
pub use manual_check_gate::RedisManualCheckGate;
pub use mcp::{McpRedisConfig, RedisMcpEvents, RedisMcpSessions};
pub use mcp_drafts::RedisMcpDrafts;
pub use mcp_invalidation::RedisCredentialInvalidation;
pub use oauth_tokens::RedisOauthTokens;
pub use personal_tokens::RedisPersonalTokens;
pub use priority_queue::RedisPriorityQueue;
pub use route_pins::RedisRoutePins;
pub use sandbox_cache::RedisSandboxCache;
pub use script::Script;
pub use session_summary::RedisSessionSummaries;
pub use sessions::RedisSessionStore;
pub use shadow_stage::RedisShadowStage;
pub use sidecar_claims::RedisSidecarClaims;
pub use smart_adaptive_session::RedisAdaptiveSessions;
pub use smart_affinity::RedisSmartAffinity;
pub use smart_breaker::{BreakerKey, RedisSmartBreaker};
pub use smart_session::RedisSmartSession;
pub use token_lock::RedisTokenLock;
