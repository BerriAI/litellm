#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared plumbing of integration drivers (design §8.19.6): the policy-bound egress every
//! destination is sent through. Driver families depend on this crate and never on each other.

pub mod egress;

pub use egress::{EgressConfig, EgressFactory, RESPONSE_LIMIT};
