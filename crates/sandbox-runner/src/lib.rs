#![deny(warnings)]
#![forbid(unsafe_code)]
//! The sandbox runner service (design §8.10.13): stdio MCP servers and sandbox workloads run here,
//! never in the gateway process. It depends on `util`, `domain` and `ports::sandbox` only.

pub mod api;
pub mod backend;
pub mod bridge;
pub mod code_exec;
pub mod config;
pub mod egress;
pub mod harness;
pub mod lifecycle;
pub mod registry;
pub mod server;
pub mod tls;
pub mod token;
