#![deny(warnings)]
#![forbid(unsafe_code)]
//! Integration drivers that post events to a destination the tenant names (design §8.19.2 B,
//! §8.19.9). Every send goes through the egress the framework hands in.

pub mod config;
pub mod generic_api;
pub mod presets;
