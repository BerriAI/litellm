//! Guardrail framework (design §8.20): protocol views, mount resolution and execution.

pub mod admin;
pub mod apply;
pub mod billing;
pub mod binder;
pub mod chunk;
pub mod content_lists;
pub mod errors;
pub mod logging;
pub mod mcp_hooks;
pub mod model_caller;
pub mod plugin;
pub mod resolver;
pub mod retrieval;
pub mod runner;
mod stage;
pub mod stream;
pub mod usage;
pub mod verdicts;
pub mod view;
