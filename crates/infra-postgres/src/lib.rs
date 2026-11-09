#![deny(warnings)]
#![forbid(unsafe_code)]
//! PostgreSQL adapters: schema verification, identifier and timestamp conversions.

pub mod auth;
pub mod billing;
pub mod catalog;
pub mod credentials;
pub mod durability;
pub mod end_users;
pub mod event_log;
pub mod error;
pub mod export_runs;
pub mod idempotency;
pub mod ids;
pub mod instances;
pub mod integrations;
mod integrations_admin;
pub mod jobs;
pub mod kek;
pub mod keys;
pub mod listener;
pub mod models;
pub mod partitions;
pub mod platform_stats;
pub mod pools;
pub mod pricing;
pub mod revision;
pub mod schema;
pub mod scrape_stats;
pub mod seed;
pub mod snapshot;
pub mod team_deks;
pub mod tenancy;
