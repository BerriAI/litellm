#![deny(warnings)]
#![forbid(unsafe_code)]
//! Application layer: use-case orchestration over `domain` and `ports`.

pub mod admin;
pub mod admission;
pub mod alerting;
pub mod agents;
pub mod auth;
pub mod billing;
pub mod bridge;
pub mod cache;
pub mod catalog;
pub mod config;
pub mod end_users;
pub mod error;
pub mod guardrails;
pub mod identity;
pub mod inference;
pub mod integrations;
pub mod jobs;
pub mod license;
pub mod mcp;
pub mod oauth;
pub mod ops;
pub mod passthrough;
pub mod platform;
pub mod plugins;
pub mod policy;
pub mod pricing;
pub mod prompts;
pub mod providers;
pub mod request_log;
pub mod resources;
pub mod responses;
pub mod router;
pub mod sandbox;
pub mod secrets;
pub mod session_summary;
pub mod session;
pub mod subcall;
pub mod uploads;

use litellm_ports::clock::{Clock, IdGen, RandomDraw, SecretRng};
use rand::RngCore;

/// Wall-clock [`Clock`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> jiff::Timestamp {
        jiff::Timestamp::now()
    }
}

/// [`IdGen`] producing fresh random ULIDs.
#[derive(Debug, Clone, Copy, Default)]
pub struct UlidGen;

impl IdGen for UlidGen {
    fn ulid(&self) -> ulid::Ulid {
        ulid::Ulid::new()
    }
}

/// [`SecretRng`] over the operating system's CSPRNG (D18).
#[derive(Debug, Clone, Copy, Default)]
pub struct OsSecretRng;

impl SecretRng for OsSecretRng {
    fn fill(&self, buf: &mut [u8]) {
        rand::rngs::OsRng.fill_bytes(buf);
    }
}

/// [`RandomDraw`] over the operating system's random source (D43).
#[derive(Debug, Clone, Copy, Default)]
pub struct OsRandom;

impl RandomDraw for OsRandom {
    fn draw(&self) -> u64 {
        rand::rngs::OsRng.next_u64()
    }
}
