#![deny(warnings)]
#![forbid(unsafe_code)]
//! Sources and engines of prompt text (design §8.23.1): the sandboxed template engine, and later
//! the external prompt source adapters.

mod repository;
mod template;

pub use repository::RepositorySource;
pub use template::{CompiledTemplate, EngineLimits, MiniJinjaEngine};
