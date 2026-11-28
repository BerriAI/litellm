#![deny(warnings)]
#![forbid(unsafe_code)]
//! The gateway side of the sandbox runner boundary (design §8.10.13): request token signing, the
//! one-use secret envelope and the mTLS client implementing `ports::sandbox::SandboxRunner`.

pub mod client;
pub mod token;
