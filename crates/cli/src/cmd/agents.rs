use clap::Args;
use http::Method;
use litellm_client::{Client, encode_path};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::keys::{create_body, resolve_team};
use super::{Ctx, write_opts_with_key};
use crate::exit::CliError;
use crate::store::CredentialStore;

const KEYS: &str = "/admin/v1/keys";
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

/// The virtual key a tool runs with. The login token cannot call inference, so the CLI holds a
/// key named `integration:<agent>:<host>`: the one saved locally when there is one, else (the
/// secret is shown only once, so a key that exists without a local copy) a rotation of the
/// existing key, else a new key. The gateway records its origin as `cli_login`, owned by you.
pub async fn ensure_integration_key(
    ctx: &Ctx,
    client: &Client,
    agent: &str,
) -> Result<SecretValue, CliError> {
    let name = integration_key_name(agent);
    if let Some(saved) = ctx.store.load_key(&ctx.profile_name, &name)? {
        return Ok(saved);
    }
    let query = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("q", &name)
        .append_pair("owner", "me")
        .finish();
    let (found, _) = client.admin().get(&format!("{KEYS}?{query}")).await?;
    let existing = found
        .get("items")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|item| item.get("name").and_then(Value::as_str) == Some(name.as_str()))
        .and_then(|item| item.get("id").and_then(Value::as_str).map(str::to_owned));
    let issued = match existing {
        Some(id) => {
            let path = encode_path(&["admin", "v1", "keys", &id, "rotate"]);
            client
                .admin()
                .send(Method::POST, &path, Some(&json!({})), &write_opts_with_key())
                .await?
                .0
        }
        None => {
            let team = resolve_team(ctx, client, None).await?;
            let body = create_body(&team, &name, &[], &[]);
            client
                .admin()
                .send(Method::POST, KEYS, Some(&body), &write_opts_with_key())
                .await?
                .0
        }
    };
    let secret = secret_of(&issued)?;
    ctx.store.save_key(&ctx.profile_name, &name, &secret)?;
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
    let status = command
        .status()
        .await
        .map_err(|e| CliError::other(format!("could not start `{}`: {}", agent.name(), e.kind())))?;
    match status.code() {
        Some(0) => Ok(()),
        Some(code) => Err(CliError::child_exit(u8::try_from(code).unwrap_or(1))),
        None => Err(CliError::child_exit(1)),
    }
}
