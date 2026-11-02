//! Admission (design §8.2): rate limits, concurrency permits and their degraded mode, and the
//! uncertain-backlog / contract-pause guard (D9, R8).

pub mod backlog;
pub mod degrade;
