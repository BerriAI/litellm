#![deny(warnings)]
#![forbid(unsafe_code)]
//! PostgreSQL adapters: schema verification, identifier and timestamp conversions.

pub mod async_jobs;
pub mod audit;
pub mod auth;
pub mod billing;
pub mod catalog;
pub mod credentials;
pub mod durability;
pub mod end_users;
pub mod error;
pub mod idempotency;
pub mod identity;
pub mod ids;
pub mod instances;
pub mod invitations;
pub mod jobs;
pub mod kek;
pub mod keys;
pub mod license;
pub mod listener;
pub mod logins;
pub mod mcp;
pub mod mcp_credentials;
pub mod models;
pub mod oauth;
pub mod org_dek;
pub mod partitions;
pub mod passthrough;
pub mod pools;
pub mod pricing;
pub mod resources;
pub mod responses;
pub mod revision;
pub mod sandbox_view;
pub mod schema;
pub mod scim;
pub mod seed;
pub mod snapshot;
pub mod spec_attestations;
pub mod team_deks;
pub mod tenancy;
