#![deny(warnings)]
#![forbid(unsafe_code)]
//! Guardrail drivers that decide locally: no network, no vendor and no billing (design §8.20.10,
//! §8.20.11). Each driver is registered under its manifest name by the generated registry.

pub mod block_code;
pub mod cel;
pub mod content_filter;
pub mod hide_secrets;
pub mod mcp_security;
pub mod prompt_injection;
pub mod sensitive_routing;
pub mod tool_permission;
