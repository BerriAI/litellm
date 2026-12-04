use std::process::ExitStatus;

use clap::Args;
use http::Method;
use litellm_client::{Client, WriteOptions};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use tokio::process::{Child, Command};
use tokio::signal::unix::{Signal, SignalKind, signal};

use super::Ctx;
use super::configure::{codex_config_path, settings_error};
use super::keys::resolve_team;
use super::statusline::CODEX_HOOK_COMMAND;
use crate::exit::CliError;
use crate::oauth::now_seconds;
use crate::settings::codex::declares_hooks;
use crate::settings::pi;
use crate::store::SavedKey;

const CLI_KEYS: &str = "/admin/v1/me/cli-keys";
const CODEX_KEY_VARIABLE: &str = "LITELLM_API_KEY";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agent {
    Claude,
    Codex,
    Opencode,
    Pi,
}

impl Agent {
    pub fn name(self) -> &'static str {
        match self {
            Agent::Claude => "claude",
            Agent::Codex => "codex",
            Agent::Opencode => "opencode",
            Agent::Pi => "pi",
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

const OPENCODE_CONFIG_VARIABLE: &str = "OPENCODE_CONFIG_CONTENT";
const OPENAI_KEY_VARIABLE: &str = "OPENAI_API_KEY";
const OPENAI_BASE_VARIABLE: &str = "OPENAI_BASE_URL";
const HOME_VARIABLE: &str = "HOME";
const PI_AGENT_DIR_VARIABLE: &str = "PI_CODING_AGENT_DIR";
const CHAT_MODES: [&str; 2] = ["chat", "responses"];

/// One model of `GET /v1/models` with the parts of its `x_litellm` extension the tools need.
struct ListedModel {
    id: String,
    mode: Option<String>,
    max_input_tokens: Option<u64>,
    max_output_tokens: Option<u64>,
    efforts: Option<Vec<String>>,
}

/// Whether a gateway-supplied id or effort may enter a generated tool config. OpenCode replaces
/// `{env:NAME}` and `{file:PATH}` inside its config text, and the model list comes from the
/// gateway (a model name can be set by another tenant's admin), so only plain identifier
/// characters pass: `[A-Za-z0-9._:/@-]+`. Braces never do.
fn is_plain_token(text: &str) -> bool {
    !text.is_empty()
        && text.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'/' | b'@' | b'-')
        })
}

/// The models the key may use, each once, in the order the gateway lists them. A model whose id
/// is not a plain token is left out and counted in one warning that never quotes the value;
/// reasoning efforts that are not plain tokens are dropped the same way.
async fn list_models(ctx: &Ctx, key: &SecretValue) -> Result<Vec<ListedModel>, CliError> {
    let client = ctx.client_with_key(key.clone())?;
    let list = client.data().models().await?;
    let mut seen = std::collections::HashSet::new();
    let mut skipped = 0_usize;
    let mut models = Vec::new();
    for model in list.data {
        if !seen.insert(model.id.clone()) {
            continue;
        }
        if !is_plain_token(&model.id) {
            skipped += 1;
            continue;
        }
        let info = model.x_litellm.unwrap_or_default();
        models.push(ListedModel {
            id: model.id,
            mode: info.mode,
            max_input_tokens: info.max_input_tokens,
            max_output_tokens: info.max_output_tokens,
            efforts: info.supported_reasoning_efforts.map(|efforts| {
                efforts
                    .into_iter()
                    .filter(|effort| is_plain_token(effort))
                    .collect()
            }),
        });
    }
    if skipped > 0 {
        eprintln!(
            "litellm: left {skipped} model(s) out of the tool config: the id has characters outside A-Za-z0-9._:/@-"
        );
    }
    Ok(models)
}

/// An OpenCode model entry. OpenCode 1.x builds its own variants for a reasoning model and
/// replaces them only through `reasoning_options`; 2.x ignores `reasoning` and `reasoning_options`
/// and builds its own variants unless the entry lists some. So the efforts go in all three, and a
/// model that takes none lists an empty `variants`.
fn opencode_model_entry(model: &ListedModel) -> Value {
    let mut entry = Map::new();
    entry.insert("name".to_owned(), json!(model.id));
    if let (Some(context), Some(output)) = (model.max_input_tokens, model.max_output_tokens) {
        entry.insert(
            "limit".to_owned(),
            json!({"context": context, "output": output}),
        );
    }
    match model.efforts.as_deref() {
        None => {}
        Some([]) => {
            entry.insert("variants".to_owned(), json!({}));
        }
        Some(efforts) => {
            entry.insert("reasoning".to_owned(), json!(true));
            entry.insert(
                "reasoning_options".to_owned(),
                json!([{"type": "effort", "values": efforts}]),
            );
            let variants: Map<String, Value> = efforts
                .iter()
                .map(|effort| (effort.clone(), json!({"reasoningEffort": effort})))
                .collect();
            entry.insert("variants".to_owned(), Value::Object(variants));
        }
    }
    Value::Object(entry)
}

/// The `OPENCODE_CONFIG_CONTENT` that declares the gateway as OpenCode provider `litellm`: one
/// entry per chat-capable model (mode chat, responses or unknown), so OpenCode's picker mirrors
/// what the key can call. The key is read back through `{env:OPENAI_API_KEY}`, so it never lands
/// in the config text. OpenCode merges this inline config over the user's own files.
fn opencode_config(base: &str, models: &[ListedModel]) -> String {
    let entries: Map<String, Value> = models
        .iter()
        .filter(|m| {
            m.mode
                .as_deref()
                .is_none_or(|mode| CHAT_MODES.contains(&mode))
        })
        .map(|m| (m.id.clone(), opencode_model_entry(m)))
        .collect();
    json!({"provider": {"litellm": {
        "npm": "@ai-sdk/openai-compatible",
        "name": "LiteLLM",
        "options": {
            "baseURL": format!("{base}/v1"),
            "apiKey": format!("{{env:{OPENAI_KEY_VARIABLE}}}"),
        },
        "models": entries,
    }}})
    .to_string()
}

/// `-c hooks.Stop=[...]` replaces the user's whole Stop list, so a config that declares hooks
/// keeps its own and ours is left out.
fn codex_stop_hook_args(ctx: &Ctx) -> Vec<String> {
    let declared = codex_config_path(ctx)
        .ok()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .is_some_and(|text| declares_hooks(&text));
    if declared {
        eprintln!(
            "litellm: your Codex config already declares hooks; not adding the routed-model Stop hook"
        );
        return Vec::new();
    }
    let command = Value::String(CODEX_HOOK_COMMAND.to_owned());
    vec![
        "-c".to_owned(),
        format!("hooks.Stop=[{{hooks=[{{type=\"command\",command={command}}}]}}]"),
    ]
}

/// What a tool needs on top of its own command line: environment, leading arguments (before the
/// user's, so a user's `--model` wins), and the `models.json` entry to take out again after.
struct Prepared {
    env: Vec<(&'static str, String)>,
    args: Vec<String>,
    pi_entry: Option<pi::Synced>,
}

/// pi has no base URL variable: its `models.json` gets a provider entry with the gateway's models,
/// and a `--model` pin because pi ignores a bare `--provider` when it picks the startup model.
async fn prepare_pi(ctx: &Ctx, key: &SecretValue, base: &str) -> Result<Prepared, CliError> {
    let models = list_models(ctx, key).await?;
    let first = models
        .first()
        .ok_or_else(|| {
            CliError::other(
                "the gateway lists no models for your key; pi would have nothing to run",
            )
        })?
        .id
        .clone();
    let path = pi::models_json_path(
        ctx.env.var(PI_AGENT_DIR_VARIABLE).as_deref(),
        ctx.env.var(HOME_VARIABLE).as_deref(),
    )
    .ok_or_else(|| CliError::usage("HOME is not set"))?;
    let pi_models: Vec<pi::PiModel> = models
        .into_iter()
        .map(|m| pi::PiModel {
            id: m.id,
            context_window: m.max_input_tokens,
            max_tokens: m.max_output_tokens,
            efforts: m.efforts,
        })
        .collect();
    let synced = pi::sync(&path, &pi::provider_block(base, &pi_models)).map_err(settings_error)?;
    eprintln!(
        "litellm: synced {} gateway models into {}",
        pi_models.len(),
        path.display()
    );
    Ok(Prepared {
        env: vec![(pi::KEY_VARIABLE, key.expose().to_owned())],
        args: vec!["--model".to_owned(), format!("{}/{first}", pi::PROVIDER)],
        pi_entry: Some(synced),
    })
}

/// OpenCode reads the OpenAI variables; the model list is handed over inline unless the caller
/// already set `OPENCODE_CONFIG_CONTENT`. A failed listing only costs the synced list.
async fn prepare_opencode(ctx: &Ctx, key: &SecretValue, base: &str) -> Prepared {
    let mut env = vec![
        (OPENAI_BASE_VARIABLE, format!("{base}/v1")),
        (OPENAI_KEY_VARIABLE, key.expose().to_owned()),
    ];
    if ctx.env.var(OPENCODE_CONFIG_VARIABLE).is_none() {
        match list_models(ctx, key).await {
            Ok(models) => env.push((OPENCODE_CONFIG_VARIABLE, opencode_config(base, &models))),
            Err(error) => eprintln!(
                "litellm: could not list the gateway models ({error}); OpenCode starts without a synced model list"
            ),
        }
    }
    Prepared {
        env,
        args: Vec::new(),
        pi_entry: None,
    }
}

async fn prepare(
    ctx: &Ctx,
    agent: Agent,
    key: &SecretValue,
    base: &str,
) -> Result<Prepared, CliError> {
    match agent {
        Agent::Claude => Ok(Prepared {
            env: vec![
                ("ANTHROPIC_BASE_URL", base.to_owned()),
                ("ANTHROPIC_AUTH_TOKEN", key.expose().to_owned()),
            ],
            args: Vec::new(),
            pi_entry: None,
        }),
        Agent::Codex => {
            let mut args = vec![
                "-c".to_owned(),
                "model_provider=\"litellm\"".to_owned(),
                "-c".to_owned(),
                format!("model_providers.litellm.base_url=\"{base}/v1\""),
                "-c".to_owned(),
                format!("model_providers.litellm.env_key=\"{CODEX_KEY_VARIABLE}\""),
                "-c".to_owned(),
                "model_providers.litellm.wire_api=\"responses\"".to_owned(),
            ];
            args.extend(codex_stop_hook_args(ctx));
            Ok(Prepared {
                env: vec![(CODEX_KEY_VARIABLE, key.expose().to_owned())],
                args,
                pi_entry: None,
            })
        }
        Agent::Opencode => Ok(prepare_opencode(ctx, key, base).await),
        Agent::Pi => prepare_pi(ctx, key, base).await,
    }
}

/// SIGTERM and SIGHUP sent to the launcher reach the agent, and the launcher then waits for the
/// agent to exit and takes its status. SIGINT is not forwarded: the terminal delivers Ctrl-C to
/// the whole foreground group, so the agent already has it. The handlers are installed before the
/// agent starts so that no signal falls in the gap.
struct Forwarder {
    term: Signal,
    hangup: Signal,
    interrupt: Signal,
}

impl Forwarder {
    fn install() -> std::io::Result<Forwarder> {
        Ok(Forwarder {
            term: signal(SignalKind::terminate())?,
            hangup: signal(SignalKind::hangup())?,
            interrupt: signal(SignalKind::interrupt())?,
        })
    }

    async fn wait(mut self, child: &mut Child) -> std::io::Result<ExitStatus> {
        loop {
            tokio::select! {
                status = child.wait() => return status,
                _ = self.term.recv() => send_signal(child, "TERM"),
                _ = self.hangup.recv() => send_signal(child, "HUP"),
                _ = self.interrupt.recv() => {}
            }
        }
    }
}

fn send_signal(child: &Child, name: &str) {
    let Some(pid) = child.id() else {
        return;
    };
    let sent = std::process::Command::new("kill")
        .args([format!("-{name}"), pid.to_string()])
        .status()
        .is_ok_and(|status| status.success());
    if !sent {
        eprintln!("litellm: could not pass SIG{name} to the agent (pid {pid})");
    }
}

async fn run_to_exit(
    command: &mut Command,
    name: &str,
    forwarder: Forwarder,
) -> Result<ExitStatus, CliError> {
    let mut child = command
        .spawn()
        .map_err(|e| CliError::other(format!("could not start `{name}`: {}", e.kind())))?;
    forwarder
        .wait(&mut child)
        .await
        .map_err(|e| CliError::other(format!("lost `{name}`: {}", e.kind())))
}

/// Starts the tool with the gateway in its environment. The key travels in the child's
/// environment only, never in its arguments. The launcher stays until the tool exits, passes
/// SIGTERM and SIGHUP on to it, takes its exit status as its own, and takes out the temporary
/// `models.json` entry of pi.
pub async fn run(ctx: &Ctx, agent: Agent, args: AgentArgs) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    let key = ensure_integration_key(ctx, &client, agent.name()).await?;
    let base = ctx.base()?.as_str().trim_end_matches('/').to_owned();
    let forwarder = Forwarder::install()?;
    let prepared = prepare(ctx, agent, &key, &base).await?;
    let mut command = Command::new(agent.name());
    command
        .envs(
            prepared
                .env
                .iter()
                .map(|(name, value)| (*name, value.as_str())),
        )
        .args(&prepared.args)
        .args(&args.args);
    let outcome = run_to_exit(&mut command, agent.name(), forwarder).await;
    if let Some(entry) = &prepared.pi_entry {
        match pi::restore(entry) {
            Ok(true) => {}
            Ok(false) => eprintln!(
                "litellm: kept the `litellm` provider of pi's models.json: it was changed while pi ran"
            ),
            Err(error) => eprintln!("litellm: could not restore pi's models.json: {error}"),
        }
    }
    match outcome?.code() {
        Some(0) => Ok(()),
        Some(code) => Err(CliError::child_exit(u8::try_from(code).unwrap_or(1))),
        None => Err(CliError::child_exit(1)),
    }
}
