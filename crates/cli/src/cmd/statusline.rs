use std::io::Read as _;
use std::path::PathBuf;

use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Ctx;
use super::agents::{Agent, integration_key_name};
use crate::oauth::now_seconds;
use crate::store::write_private;

/// A session's answer is asked of the gateway at most once per this many seconds.
pub const CACHE_TTL_SECONDS: u64 = 5;
const DEGRADED: &str = "litellm: unavailable";
const MAX_STDIN: u64 = 1024 * 1024;
/// The command of the Codex Stop hook that `configure codex --statusline` and `litellm codex`
/// install.
pub const CODEX_HOOK_COMMAND: &str = "litellm statusline --codex-hook";

#[derive(Debug, Args)]
pub struct StatuslineArgs {
    /// Input is Claude Code's status line JSON (the default).
    #[arg(long, conflicts_with = "codex_hook")]
    pub claude: bool,
    /// Input is the JSON of a Codex Stop hook.
    #[arg(long)]
    pub codex_hook: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct Cached {
    fetched_at: u64,
    session_id: String,
    requests: u64,
    cost_display: String,
    last_served_model: String,
}

fn text_of(cached: &Cached) -> String {
    format!(
        "{} | {} req | {}",
        cached.last_served_model, cached.requests, cached.cost_display
    )
}

/// A session id is used as a file name, so only plain identifier characters pass.
pub fn safe_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn cache_file(ctx: &Ctx, session: &str) -> PathBuf {
    ctx.config
        .dir()
        .join("statusline")
        .join(format!("{session}.json"))
}

fn read_cache(path: &PathBuf, now: u64) -> Option<Cached> {
    let cached: Cached = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    (now.saturating_sub(cached.fetched_at) < CACHE_TTL_SECONDS).then_some(cached)
}

fn session_of(input: &str) -> Option<String> {
    let value: Value = serde_json::from_str(input).ok()?;
    value
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|id| safe_session_id(id))
        .map(str::to_owned)
}

async fn fetch(ctx: &Ctx, session: &str, agent: Agent) -> Option<Cached> {
    let key = ctx
        .store
        .load_key(&ctx.profile_name, &integration_key_name(agent.name()))
        .ok()??
        .secret;
    let client = ctx.client_with_key(key).ok()?;
    let summary = client.data().session_summary(session).await.ok()?;
    Some(Cached {
        fetched_at: now_seconds(),
        session_id: summary.session_id,
        requests: summary.requests,
        cost_display: summary.cost_display,
        last_served_model: summary.last_served_model,
    })
}

/// Prints the one line a status bar shows. It never fails: a gateway that is down, a missing
/// key or a broken input only change the text, and the exit code stays 0. The cache holds the
/// gateway's answer and nothing else.
pub async fn run(ctx: &Ctx, args: &StatuslineArgs) -> Result<(), crate::exit::CliError> {
    let mut input = String::new();
    // A bad stdin only means a degraded line.
    if std::io::stdin()
        .take(MAX_STDIN)
        .read_to_string(&mut input)
        .is_err()
    {
        println!("{DEGRADED}");
        return Ok(());
    }
    let agent = if args.codex_hook {
        Agent::Codex
    } else {
        Agent::Claude
    };
    let Some(session) = session_of(&input) else {
        println!("{DEGRADED}");
        return Ok(());
    };
    let path = cache_file(ctx, &session);
    if let Some(cached) = read_cache(&path, now_seconds()) {
        println!("{}", text_of(&cached));
        return Ok(());
    }
    match fetch(ctx, &session, agent).await {
        Some(fresh) => {
            if let Ok(bytes) = serde_json::to_vec(&fresh)
                && write_private(&path, &bytes).is_err()
            {
                eprintln!("litellm: could not write the status line cache");
            }
            println!("{}", text_of(&fresh));
        }
        None => println!("{DEGRADED}"),
    }
    Ok(())
}
