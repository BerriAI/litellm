#![deny(warnings)]
#![forbid(unsafe_code)]
//! Trait contracts and shared wire types between the application layer and infrastructure.

pub mod alerting;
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
pub mod egress;
pub mod end_users;
pub mod event_payloads;
pub mod guardrail;
pub mod health;
pub mod idempotency;
pub mod integration;
pub mod identity;
pub mod jobs;
pub mod key_storage;
pub mod keys;
pub mod license;
pub mod limits;
pub mod media;
pub mod models;
pub mod ops;
pub mod partitions;
pub mod passthrough;
pub mod plugin;
pub mod provider;
pub mod resources;
pub mod responses;
pub mod secrets;
pub mod session_summary;
pub mod session;
pub mod sessions;
pub mod telemetry;
pub mod tenancy;
pub mod tokenizer;
pub mod upload;
