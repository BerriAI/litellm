use std::path::PathBuf;

use clap::Subcommand;
use futures_util::TryStreamExt as _;
use litellm_client::{ClientError, encode_path};
use serde_json::Value;

use super::Ctx;
use super::configure::claude_settings_path;
use crate::exit::{CliError, CliExit};
use crate::oauth::now_seconds;
use crate::settings::undo::{backup, write_settings};
use crate::store::write_private;

/// The newest turns whose bodies go into the report, besides the failed ones.
pub const RECENT_TURNS: usize = 3;
const COMMAND_FILE: &str = "litellm-debug.md";
const COMMAND_TEXT: &str = "Run `litellm debug claude $ARGUMENTS` in the shell, then read the report it writes and explain what went wrong in that session.\n";
const METADATA_ONLY: &str =
    "Bodies are not included: you do not have the request_logs:read_body permission.";

#[derive(Debug, Subcommand)]
pub enum DebugCommand {
    /// Build a Markdown report of a Claude Code session from its request logs.
    Claude {
        session_id: String,
        /// Write the report to a file (mode 0600) instead of standard output.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Install the `/litellm-debug` slash command for Claude Code.
    InstallClaudeCommand,
}

fn is_failed(turn: &Value) -> bool {
    let status = turn
        .get("http_status")
        .and_then(Value::as_u64)
        .unwrap_or(200);
    let outcome = turn
        .get("outcome")
        .and_then(Value::as_str)
        .unwrap_or("success");
    status >= 400 || !matches!(outcome, "success" | "ok")
}

/// The turns whose bodies are fetched: every failed turn and the last [`RECENT_TURNS`].
pub fn turns_to_expand(turns: &[Value]) -> Vec<usize> {
    let recent_start = turns.len().saturating_sub(RECENT_TURNS);
    turns
        .iter()
        .enumerate()
        .filter(|(i, turn)| *i >= recent_start || is_failed(turn))
        .map(|(i, _)| i)
        .collect()
}

pub async fn run(ctx: &Ctx, command: DebugCommand) -> Result<(), CliError> {
    match command {
        DebugCommand::Claude { session_id, out } => claude(ctx, &session_id, out).await,
        DebugCommand::InstallClaudeCommand => install_command(ctx),
    }
}

async fn claude(ctx: &Ctx, session_id: &str, out: Option<PathBuf>) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    let path = encode_path(&["admin", "v1", "sessions", session_id, "request-logs"]);
    let admin = client.admin();
    let turns: Vec<Value> = admin.list(&path, &[]).try_collect().await?;
    if turns.is_empty() {
        return Err(CliError::new(
            CliExit::NotFound,
            format!("no request logs for session `{session_id}`"),
        ));
    }
    let mut bodies_allowed = true;
    let mut report = format!("# Session {session_id}\n\n");
    let expand = turns_to_expand(&turns);
    let mut sections = String::new();
    for (index, turn) in turns.iter().enumerate() {
        let id = turn
            .get("request_id")
            .and_then(Value::as_str)
            .unwrap_or("?");
        sections.push_str(&format!(
            "## Turn {} ({id})\n\n```json\n{}\n```\n\n",
            index + 1,
            serde_json::to_string_pretty(turn).unwrap_or_default()
        ));
        if bodies_allowed && expand.contains(&index) {
            let body_path = encode_path(&["admin", "v1", "request-logs", id, "body"]);
            match client.admin().get(&body_path).await {
                Ok((body, _)) => sections.push_str(&format!(
                    "Body:\n\n```json\n{}\n```\n\n",
                    serde_json::to_string_pretty(&body).unwrap_or_default()
                )),
                Err(ClientError::Forbidden(_)) => bodies_allowed = false,
                Err(ClientError::NotFound(_)) => {
                    sections.push_str("Body: expired or not stored.\n\n")
                }
                Err(other) => return Err(other.into()),
            }
        }
    }
    if !bodies_allowed {
        report = format!("{METADATA_ONLY}\n\n{report}");
    }
    report.push_str(&sections);
    match out {
        Some(file) => Ok(write_private(&file, report.as_bytes())?),
        None => {
            print!("{report}");
            Ok(())
        }
    }
}

fn install_command(ctx: &Ctx) -> Result<(), CliError> {
    let settings = claude_settings_path(ctx)?;
    let target = settings
        .parent()
        .map(|dir| dir.join("commands").join(COMMAND_FILE))
        .ok_or_else(|| CliError::other("no Claude Code directory"))?;
    if std::fs::read_to_string(&target).is_ok_and(|text| text == COMMAND_TEXT) {
        return Ok(());
    }
    backup(&target, now_seconds()).map_err(|e| CliError::other(e.to_string()))?;
    write_settings(&target, COMMAND_TEXT).map_err(|e| CliError::other(e.to_string()))
}
