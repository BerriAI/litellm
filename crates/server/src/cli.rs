//! Command line (design §4.1, §8.12).

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use litellm_ports::ops::Role;

#[derive(Debug, Parser)]
#[command(name = "litellm-server", version, about = "LiteLLM gateway server")]
pub(crate) struct Cli {
    /// Bootstrap configuration file.
    #[arg(long, default_value = "./litellm.toml", global = true)]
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
    /// Imports ledger records (JSON lines) after a point-in-time restore. Runs only with
    /// `billing.maintenance = true`; idempotent by operation and event id.
    BillingImport {
        /// The file: one settled operation with its spend event per line.
        #[arg(long)]
        file: PathBuf,
        /// Email of an active platform administrator of the database.
        #[arg(long)]
        actor: String,
    },
    /// Database maintenance.
    Db {
        #[command(subcommand)]
        action: DbAction,
    },
    /// Exits 0 when the instance at `server.listen` answers `/health/live` (`--ready`:
    /// `/health/ready`), 1 otherwise. Reads only the `[server]` table of `--config`.
    Healthcheck {
        /// Probe readiness instead of liveness.
        #[arg(long)]
        ready: bool,
    },
    /// Calls `/health/drain` of the instance at `server.listen` with `server.drain_token` of
    /// `--config` (inline or `secret://env/<VAR>`; a pre-stop hook). Reads only the `[server]`
    /// table of `--config`.
    Drain,
    /// Re-applies the key revocations and response deletions the original timeline recorded after
    /// the restore point (JSON lines). Runs only with `billing.maintenance = true`; idempotent.
    RestoreGate {
        /// The file: one `{"kind":"key_revoked","key_id":...}` or `{"kind":"response_deleted",...}` per line.
        #[arg(long)]
        file: PathBuf,
        /// Email of an active platform administrator of the database.
        #[arg(long)]
        actor: String,
    },
    /// Prints the hash of the database schema this binary was built for.
    SchemaHash,
    /// Prints an OpenAPI document (`xtask openapi` writes both for the console).
    Openapi {
        /// Which document: the management API or the data plane.
        #[arg(value_enum, default_value_t = OpenapiDocument::Admin)]
        document: OpenapiDocument,
    },
}

/// `db` actions.
#[derive(Debug, Clone, Copy, Subcommand)]
pub(crate) enum DbAction {
    /// Installs the schema into an empty database; a no-op on a database that already holds it.
    Init,
}

/// The two OpenAPI documents the server can print.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub(crate) enum OpenapiDocument {
    Admin,
    DataPlane,
}

fn parse_role(raw: &str) -> Result<Role, String> {
    raw.parse()
        .map_err(|_| "expected one of: all, data-plane, admin".to_owned())
}
