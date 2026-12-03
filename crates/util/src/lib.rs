#![deny(warnings)]
#![forbid(unsafe_code)]
//! Business-agnostic utilities shared across the workspace.

pub mod compress;
pub mod envelope;
pub mod error;
pub mod framer;
pub mod jws;
pub mod redaction;
pub mod secret;
pub mod seed;
