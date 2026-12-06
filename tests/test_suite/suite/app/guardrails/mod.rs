mod admin_lists;
mod apply;
mod billing;
pub(in crate::app) mod binder;
mod logging_only;
mod mcp_hooks;
mod model_caller;
pub(in crate::app) mod plugin;
mod resolver;
mod retrieval;
mod runner;
mod stream;
mod view;

/// The `[guardrails] output_chars_per_token` default (user ruling 2026-12-06, ruling 73), the
/// value these cases build the guardrail bound with.
pub(in crate::app) const OUTPUT_CHARS_PER_TOKEN: u64 = 64;
