//! sandbox-runner rules shared with the gateway (design §8.10.13): instance keys, the instance
//! lifecycle and admission quotas. Pure functions, no I/O.

pub mod egress;
pub mod harness;
pub mod harness_wire;
pub mod instance;
pub mod profile;
pub mod quota;
pub mod session;
pub mod spec;
pub mod token;
pub mod wire;
