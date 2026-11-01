#![deny(warnings)]
#![forbid(unsafe_code)]
//! Application layer: use-case orchestration over `domain` and `ports`.

pub mod admin;
pub mod admission;
pub mod billing;
pub mod catalog;
pub mod config;
pub mod end_users;
pub mod jobs;
pub mod ops;
pub mod secrets;

use litellm_ports::clock::{Clock, IdGen};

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
