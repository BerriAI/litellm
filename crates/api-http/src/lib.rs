#![deny(warnings)]
#![forbid(unsafe_code)]
//! HTTP surface: axum routers and inbound protection over `litellm-app` (design §4.1).

pub mod inbound;
pub mod ops;
