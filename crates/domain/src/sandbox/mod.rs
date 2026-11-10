//! sandbox-runner rules shared with the gateway (design §8.10.13): instance keys, the instance
//! lifecycle and admission quotas. Pure functions, no I/O.

pub mod instance;
pub mod quota;
pub mod spec;
