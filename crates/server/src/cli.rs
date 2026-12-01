//! Command line (design §4.1, §8.12).

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use litellm_ports::ops::Role;

#[derive(Debug, Parser)]
#[command(name = "litellm-server", version, about = "LiteLLM gateway server")]
pub(crate) struct Cli {
    /// Bootstrap configuration file.
    #[arg(long, default_value = "./litellm.toml")]
    pub(crate) config: PathBuf,
    /// Components this instance runs: all, data-plane or admin.
    #[arg(long, default_value = "all", value_parser = parse_role)]
    pub(crate) role: Role,
    #[command(subcommand)]
    pub(crate) command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Validates a bootstrap configuration file offline.
    CheckConfig {
        /// The configuration file to check.
        file: PathBuf,
        /// A seed file to check as well (syntax, payloads, references); no database is touched.
        #[arg(long)]
        seed: Option<PathBuf>,
    },
    /// Prints the hash of the database schema this binary was built for.
    SchemaHash,
    /// Prints the OpenAPI document of the management API (`xtask openapi` writes it for the console).
    Openapi,
}

fn parse_role(raw: &str) -> Result<Role, String> {
    raw.parse()
        .map_err(|_| "expected one of: all, data-plane, admin".to_owned())
}
