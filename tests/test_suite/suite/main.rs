#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod harness;

mod bench;

mod bench_g3;

mod bench_g6;

mod workspace;

mod xtask;

mod util;

mod p10_closure;

mod not_applicable_features;

mod domain;

mod deploy;

mod cli;

mod client;

mod console;

mod infra_postgres;

mod api_http;
mod app;
mod http_identity;
mod http_mcp;
mod infra_guardrails;
mod infra_http;
mod infra_identity;
mod infra_integrations;
mod infra_mcp;

mod infra_providers;
mod mcp_interop;

mod infra_cloud_auth;

mod infra_documents;

mod infra_prompt_sources;

mod infra_a2a;

mod infra_telemetry;

mod infra_secrets;

mod infra_tokenizer;

mod infra_redis;

mod infra_alerting;

mod infra_cache;

mod infra_cache_object;

mod infra_cache_semantic;

mod infra_license;

mod e2e;

mod release;

pub(crate) mod server;

mod p9_regression;

mod protocol;

mod sdk;

mod sdk_p4;

mod sandbox_runner;

#[path = "../support/mod.rs"]
mod support;
