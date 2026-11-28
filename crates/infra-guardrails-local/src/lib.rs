#![deny(warnings)]
#![forbid(unsafe_code)]
//! Guardrail drivers that decide without a vendor service: rules in process, or a model of the
//! gateway reached through the request's `ModelCaller` (design §8.20.10, §8.20.11). Each driver is
//! registered under its manifest name by the generated registry.

pub mod block_code;
pub mod cel;
pub mod content_filter;
pub mod decision_model;
pub mod hide_secrets;
pub mod llama_guard;
pub mod llm_judge;
pub mod mcp_security;
pub mod prompt_injection;
pub mod semantic_guard;
pub mod sensitive_routing;
pub mod tool_permission;
