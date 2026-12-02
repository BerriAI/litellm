use clap::Args;
use http::Method;
use litellm_client::{Client, WriteOptions};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::Ctx;
use super::keys::resolve_team;
use crate::exit::CliError;
use crate::oauth::now_seconds;
use crate::store::SavedKey;

const CLI_KEYS: &str = "/admin/v1/me/cli-keys";
const CODEX_KEY_VARIABLE: &str = "LITELLM_API_KEY";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agent {
    Claude,
    Codex,
}

impl Agent {
    pub fn name(self) -> &'static str {
        match self {
            Agent::Claude => "claude",
            Agent::Codex => "codex",
        }
    }
}

#[derive(Debug, Args)]
pub struct AgentArgs {
    /// Arguments passed to the tool (after `--`).
    #[arg(last = true)]
    pub args: Vec<String>,
}

pub fn hostname() -> String {
    std::process::Command::new("hostname")
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|text| text.trim().to_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "localhost".to_owned())
}

pub fn integration_key_name(agent: &str) -> String {
    format!("integration:{agent}:{}", hostname())
}

fn secret_of(issued: &Value) -> Result<SecretValue, CliError> {
    issued
        .get("secret")
        .and_then(Value::as_str)
        .map(SecretValue::new)
        .ok_or_else(|| CliError::other("the gateway issued a key without a secret"))
}

/// A saved key is reused until a day before it expires.
const REISSUE_MARGIN_SECONDS: u64 = 24 * 60 * 60;

/// The virtual key a tool runs with. The login token cannot call inference, so the gateway issues
/// the CLI a key named `integration:<agent>:<host>` through `POST /admin/v1/me/cli-keys`: one
/// transaction on the server replaces the earlier key of that name and records its origin as
/// `cli_login`. The key is saved locally (the secret is shown once) and reused until it nears its
/// expiry. Contract: feature/server-cli, `me.rs` `cli_login_key`.
pub async fn ensure_integration_key(
    ctx: &Ctx,
    client: &Client,
    agent: &str,
) -> Result<SecretValue, CliError> {
    let name = integration_key_name(agent);
    if let Some(saved) = ctx.store.load_key(&ctx.profile_name, &name)? {
        let fresh = saved
            .expires_at
            .is_none_or(|at| now_seconds() + REISSUE_MARGIN_SECONDS < at);
        if fresh {
            return Ok(saved.secret);
        }
    }
    let team = resolve_team(ctx, client, None).await?;
    let body = json!({"team_id": team, "name": name});
    let (issued, _) = client
        .admin()
        .send(
            Method::POST,
            CLI_KEYS,
            Some(&body),
            &WriteOptions::default(),
        )
        .await?;
    let secret = secret_of(&issued)?;
    let expires_at = issued
        .get("expires_at")
        .and_then(Value::as_str)
        .and_then(|text| text.parse::<jiff::Timestamp>().ok())
        .and_then(|at| u64::try_from(at.as_second()).ok());
    let saved = SavedKey {
        secret: secret.clone(),
        expires_at,
    };
    ctx.store.save_key(&ctx.profile_name, &name, &saved)?;
    Ok(secret)
}

/// Starts the tool with the gateway in its environment. The key travels in the child's
/// environment only, never in its arguments; its exit status is ours.
pub async fn run(ctx: &Ctx, agent: Agent, args: AgentArgs) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    let key = ensure_integration_key(ctx, &client, agent.name()).await?;
    let base = ctx.base()?.to_string();
    let mut command = tokio::process::Command::new(agent.name());
    match agent {
        Agent::Claude => {
            command
                .env("ANTHROPIC_BASE_URL", base.trim_end_matches('/'))
                .env("ANTHROPIC_AUTH_TOKEN", key.expose());
        }
        Agent::Codex => {
            let v1 = format!("{}/v1", base.trim_end_matches('/'));
            command
                .env(CODEX_KEY_VARIABLE, key.expose())
                .arg("-c")
                .arg("model_provider=\"litellm\"")
                .arg("-c")
                .arg(format!("model_providers.litellm.base_url=\"{v1}\""))
                .arg("-c")
                .arg(format!(
                    "model_providers.litellm.env_key=\"{CODEX_KEY_VARIABLE}\""
                ))
                .arg("-c")
                .arg("model_providers.litellm.wire_api=\"responses\"");
        }
    }
    command.args(&args.args);
    let status = command.status().await.map_err(|e| {
        CliError::other(format!("could not start `{}`: {}", agent.name(), e.kind()))
    })?;
    match status.code() {
        Some(0) => Ok(()),
        Some(code) => Err(CliError::child_exit(u8::try_from(code).unwrap_or(1))),
        None => Err(CliError::child_exit(1)),
    }
}
