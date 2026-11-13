#![deny(warnings)]
#![forbid(unsafe_code)]
//! Trait contracts and shared wire types between the application layer and infrastructure.

pub mod async_jobs;
pub mod audit;
pub mod auth;
pub mod billing;
pub mod cache;
pub mod catalog;
pub mod clock;
pub mod config;
pub mod continuity;
pub mod credentials;
pub mod end_users;
pub mod health;
pub mod idempotency;
pub mod identity;
pub mod jobs;
pub mod keys;
pub mod license;
pub mod limits;
pub mod mcp;
pub mod media;
pub mod oauth;
pub mod models;
pub mod ops;
pub mod partitions;
pub mod passthrough;
pub mod plugin;
pub mod provider;
pub mod resources;
pub mod responses;
pub mod sandbox;
pub mod search;
pub mod secrets;
pub mod session;
pub mod sessions;
pub mod spec_attestation;
pub mod telemetry;
pub mod tenancy;
pub mod tokenizer;
pub mod upload;
