#![deny(warnings)]
#![forbid(unsafe_code)]
//! HTTP surface: axum routers and inbound protection over `litellm-app` (design §4.1).

pub mod admin;
pub mod auth;
pub mod auth_v1;
pub mod client_ip;
pub mod error;
pub mod files;
pub mod inbound;
pub mod inference;
pub mod jobs;
pub mod media;
pub mod onboarding;
pub mod ops;
pub mod passthrough;
pub mod realtime;
pub mod resources;
mod responses;
pub mod scim;
pub mod session;
