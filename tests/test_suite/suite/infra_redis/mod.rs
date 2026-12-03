//! `litellm-infra-redis`: the client (`client`), the per-scope limiter scripts (`limiter`),
//! their arithmetic against domain (`limiter_equivalence`) and the appendix A.3.3.1 behaviour
//! differences (`limiter_diff`), shared deployment health (`health`), and sessions, one-time flow
//! state, SAML replay protection and login throttling (`sessions`).

mod alert_windows;
mod background_wake;
mod client;
mod health;
mod health_opened;
pub(crate) mod limiter;
mod limiter_diff;
mod limiter_equivalence;
pub(crate) mod mcp;
mod p5_oauth_tokens;
mod sandbox_cache;
mod session_summary;
mod shadow_stage;
mod sessions;
mod smart_adaptive_session;
mod smart_affinity;
mod smart_breaker;

mod budget_window;
mod priority_queue;
mod prompt_cache;
