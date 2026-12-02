#![deny(warnings)]
#![forbid(unsafe_code)]
//! The `litellm` command line (design 8.27.1). Each subcommand is a thin call of
//! `litellm-client`; the credential store, the exit codes and the output formats live here once.

pub mod cmd;
pub mod exit;
pub mod oauth;
pub mod output;
pub mod settings;
pub mod store;
