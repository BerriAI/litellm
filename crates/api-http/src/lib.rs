#![deny(warnings)]
#![forbid(unsafe_code)]
//! HTTP surface: axum routers and inbound protection over `litellm-app` (design §4.1).

pub mod auth;
pub mod client_ip;
pub mod content_filter;
pub mod error;
pub mod inbound;
pub mod inference;
pub mod integrations;
pub mod metrics;
pub mod ops;
mod session_summary;
