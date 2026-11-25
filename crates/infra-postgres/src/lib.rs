#![deny(warnings)]
#![forbid(unsafe_code)]
//! PostgreSQL adapters: schema verification, identifier and timestamp conversions.

pub mod alerting;
pub mod async_jobs;
pub mod audit;
pub mod auth;
pub mod billing;
pub mod catalog;
pub mod credentials;
pub mod durability;
pub mod end_users;
pub mod event_log;
pub mod error;
pub mod export_runs;
pub mod guardrails;
pub mod guardrails_admin;
pub mod idempotency;
pub mod identity;
pub mod ids;
pub mod instances;
pub mod integrations;
mod integrations_admin;
pub mod invitations;
pub mod jobs;
pub mod kek;
pub mod key_storage;
pub mod keys;
pub mod license;
pub mod listener;
pub mod logins;
pub mod models;
pub mod partitions;
pub mod platform_stats;
pub mod passthrough;
pub mod pools;
pub mod pricing;
pub mod resources;
pub mod responses;
pub mod revision;
pub mod schema;
pub mod scrape_stats;
pub mod scim;
pub mod spend_alerts;
pub mod seed;
pub mod snapshot;
pub mod team_deks;
pub mod tenancy;
