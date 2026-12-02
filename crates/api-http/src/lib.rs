#![deny(warnings)]
#![forbid(unsafe_code)]
//! HTTP surface: axum routers and inbound protection over `litellm-app` (design §4.1).

pub mod a2a;
pub mod admin;
pub mod agents_list;
pub mod alerting;
pub mod apply_guardrail;
pub mod auth;
pub mod auth_v1;
pub mod claude_code;
pub mod client_ip;
pub mod console;
pub mod content_filter;
pub mod data_plane_openapi;
pub mod decisions;
pub mod error;
pub mod files;
pub mod guardrail_lists;
pub mod guardrails;
pub mod inbound;
pub mod inference;
pub mod integrations;
pub mod jobs;
pub mod mcp;
pub mod media;
pub mod memory;
pub mod metrics;
pub mod model_hub;
pub mod public_catalog;
pub mod oauth;
pub mod onboarding;
pub mod ops;
pub mod passthrough;
pub mod rag;
pub mod realtime;
pub mod request_log_mw;
pub mod resources;
mod responses;
pub mod scim;
pub mod search;
pub mod session;
pub mod skill_hub;
mod session_summary;
pub mod skills_local;
pub mod ui_config;
pub mod ui_plugins;
pub mod workflows;
