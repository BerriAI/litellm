#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI-compatible provider adapters driven by declarative specs (design §7.4).

pub mod bound;
pub mod params;
pub mod quirks;
pub mod spec;
pub mod validate;
