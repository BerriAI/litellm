//! The console: its supply-chain gates, its static hosting and its frontend suites (plan P10
//! Tasks 34 to 36 and 44).

mod aria;
mod e2e;
mod gateway_seed;
mod pages_admin_panel;
mod pages_common;
mod pages_integrations;
mod pages_models;
mod pages_platform;
mod pages_shell;
mod pages_tenancy;
mod pages_top;
mod pages_usage;
mod serving;
mod supply_chain;

use std::path::PathBuf;

use litellm_test_suite::workspace_root;

/// `tests/test_suite/fixtures/console/<name>`.
pub(crate) fn fixture(name: &str) -> PathBuf {
    workspace_root()
        .join("tests/test_suite/fixtures/console")
        .join(name)
}

pub(crate) fn fixture_json(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(name)).unwrap()).unwrap()
}
