#![deny(warnings)]
#![forbid(unsafe_code)]
//! Price catalog snapshot embedded in the binary (design §8.8).

pub mod embedded;
pub mod public_documents;
pub mod remote;
