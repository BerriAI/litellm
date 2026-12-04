//! The command tree and the context every command runs in.

pub mod admin;
pub mod agents;
pub mod auth;
pub mod autoroute;
pub mod chat;
pub mod completion;
pub mod config;
pub mod configure;
pub mod debug;
pub mod http;
pub mod keys;
pub mod models;
pub mod statusline;
pub mod tenancy;
pub mod updown;

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use litellm_client::{Auth, Client, ClientBuilder, WriteOptions};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::exit::CliError;
use crate::oauth::{self, AuthError};
use crate::output::{OutputFormat, render};
use crate::store::{
    API_KEY_VAR, ConfigStore, CredentialStore, EnvSource, Profile, config_dir, open_store,
};

/// The `litellm` command line. No option takes a secret value: credentials come from the
/// credential store, `LITELLM_API_KEY`, or standard input (`--api-key-stdin`).
#[derive(Debug, Parser)]
#[command(
    name = "litellm",
    version,
    about = "Command line for the LiteLLM gateway"
)]
pub struct Cli {
    /// The profile to use (default: `default_profile` of the config file, else `default`).
    #[arg(long, global = true)]
    pub profile: Option<String>,
    /// The gateway base URL (overrides the profile).
    #[arg(long, global = true)]
    pub base_url: Option<Url>,
    /// `table` on a terminal, `json` otherwise.
    #[arg(long, global = true, value_enum)]
    pub output: Option<OutputFormat>,
    /// A PEM file with an extra CA to trust, added to the system roots.
    #[arg(long, global = true)]
    pub ca_bundle: Option<PathBuf>,
    /// Read an API key from standard input instead of the credential store.
    #[arg(long, global = true)]
    pub api_key_stdin: bool,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Log in with the browser (PKCE) or a device code.
    Login(auth::LoginArgs),
    /// Revoke the refresh token and delete the local credentials.
    Logout,
    /// Show who the gateway thinks you are.
    Whoami,
    /// Credential helpers.
    #[command(subcommand)]
    Auth(auth::AuthCommand),
    /// Read and write the profile settings.
    #[command(subcommand)]
    Config(config::ConfigCommand),
    /// Manage virtual keys.
    #[command(subcommand)]
    Keys(keys::KeysCommand),
    /// Manage model deployments.
    #[command(subcommand)]
    Models(models::ModelsCommand),
    /// List model groups.
    #[command(name = "model-groups", subcommand)]
    ModelGroups(models::ModelGroupsCommand),
    /// Manage teams.
    #[command(subcommand)]
    Teams(tenancy::ResourceCommand),
    /// Manage users.
    #[command(subcommand)]
    Users(tenancy::ResourceCommand),
    /// Manage organizations.
    #[command(subcommand)]
    Orgs(tenancy::ResourceCommand),
    /// Manage provider credentials (the secret comes from a file or standard input).
    #[command(subcommand)]
    Credentials(tenancy::CredentialsCommand),
    /// Call a management API path with the current login.
    Http(http::HttpArgs),
    /// Chat with a model through the gateway.
    Chat(chat::ChatArgs),
    /// Start Claude Code through the gateway.
    Claude(agents::AgentArgs),
    /// Start Codex through the gateway.
    Codex(agents::AgentArgs),
    /// Start OpenCode through the gateway.
    Opencode(agents::AgentArgs),
    /// Start pi through the gateway.
    Pi(agents::AgentArgs),
    /// Write the gateway into the settings of Claude Code or Codex.
    Configure(configure::ConfigureArgs),
    /// Apply the gateway settings again.
    Reconfigure(configure::ConfigureArgs),
    /// Undo `configure` from its undo record.
    Unconfigure(configure::ConfigureArgs),
    /// Point Claude Code at the gateway until this process ends.
    Up(updown::UpArgs),
    /// Restore what a crashed `up` left behind.
    Down,
    /// Print the status line of a Claude Code or Codex session.
    Statusline(statusline::StatuslineArgs),
    /// Session debug reports.
    #[command(subcommand)]
    Debug(debug::DebugCommand),
    /// Administration of the gateway itself.
    #[command(subcommand)]
    Admin(admin::AdminCommand),
    /// Print a shell completion script to standard output.
    Completion(completion::CompletionArgs),
    /// Router profile helpers. `start` and `stop` do not exist: the gateway runs the router.
    #[command(subcommand)]
    Autoroute(autoroute::AutorouteCommand),
}

/// What a command knows about the run: where config lives, which profile, which gateway.
pub struct Ctx {
    pub config: ConfigStore,
    pub store: Box<dyn CredentialStore>,
    pub profile_name: String,
    pub profile: Profile,
    pub base_url: Option<Url>,
    pub ca_bundle: Option<PathBuf>,
    pub format: OutputFormat,
    pub env: Box<dyn EnvSource>,
    stdin_key: Option<SecretValue>,
}

impl Ctx {
    pub fn new(cli: &Cli, env: Box<dyn EnvSource>) -> Result<Ctx, CliError> {
        let dir = config_dir(env.as_ref())?;
        let config = ConfigStore::new(dir.clone());
        let profile_name = match &cli.profile {
            Some(name) => name.clone(),
            None => config.default_profile_name()?,
        };
        let profile = config.profile(&profile_name)?;
        let stdin_key = if cli.api_key_stdin {
            let mut text = String::new();
            std::io::stdin().read_to_string(&mut text)?;
            let key = text.trim();
            if key.is_empty() {
                return Err(CliError::usage("--api-key-stdin read an empty key"));
            }
            Some(SecretValue::new(key))
        } else {
            None
        };
        Ok(Ctx {
            store: open_store(&dir),
            base_url: cli.base_url.clone().or_else(|| profile.base_url.clone()),
            ca_bundle: cli.ca_bundle.clone().or_else(|| profile.ca_bundle.clone()),
            format: OutputFormat::for_stdout(cli.output),
            config,
            profile_name,
            profile,
            env,
            stdin_key,
        })
    }

    pub fn base(&self) -> Result<&Url, CliError> {
        self.base_url.as_ref().ok_or_else(|| {
            CliError::usage(
                "no gateway URL; run `litellm config set base_url <url>` or pass --base-url",
            )
        })
    }

    fn builder(&self) -> Result<ClientBuilder, CliError> {
        let mut builder = ClientBuilder::new(self.base()?.clone())
            .user_agent(&format!("litellm-cli/{}", env!("CARGO_PKG_VERSION")));
        if let Some(path) = &self.ca_bundle {
            let pem = std::fs::read(path)
                .map_err(|e| CliError::usage(format!("cannot read the CA bundle: {}", e.kind())))?;
            builder = builder.ca_bundle_pem(pem);
        }
        Ok(builder)
    }

    /// A client without credentials (login, discovery).
    pub fn anonymous_client(&self) -> Result<Client, CliError> {
        Ok(self.builder()?.build()?)
    }

    /// A client that sends `key` as its bearer credential.
    pub fn client_with_key(&self, key: SecretValue) -> Result<Client, CliError> {
        Ok(self.builder()?.auth(Auth::Bearer(key)).build()?)
    }

    fn api_key(&self) -> Option<SecretValue> {
        self.stdin_key
            .clone()
            .or_else(|| self.env.var(API_KEY_VAR).map(SecretValue::new))
    }

    /// A client for the management API: the API key when one is given (it never touches disk),
    /// otherwise the stored login, refreshed first when it has expired.
    pub async fn admin_client(&self) -> Result<Client, CliError> {
        if let Some(key) = self.api_key() {
            return self.client_with_key(key);
        }
        let Some(mut creds) = self.store.load(&self.profile_name)? else {
            return Err(AuthError::NotLoggedIn.into());
        };
        if oauth::is_expired(&creds, oauth::now_seconds()) {
            let anonymous = self.anonymous_client()?;
            let base = self.base()?;
            let discovery = oauth::discover(&anonymous).await?;
            creds = oauth::refresh(
                &anonymous,
                base,
                &discovery,
                self.store.as_ref(),
                &self.profile_name,
                &creds,
            )
            .await?;
        }
        self.client_with_key(creds.access_token)
    }

    pub fn print(&self, value: &Value) -> Result<(), CliError> {
        let mut out = std::io::stdout().lock();
        render(self.format, value, &mut out)?;
        out.flush()?;
        Ok(())
    }
}

/// A JSON document from a file or, with `-`, standard input.
pub fn read_json_source(source: &str) -> Result<Value, CliError> {
    let text = read_text_source(source)?;
    serde_json::from_str(&text)
        .map_err(|e| CliError::usage(format!("the input is not valid JSON ({e})")))
}

pub fn read_text_source(source: &str) -> Result<String, CliError> {
    if source == "-" {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text)?;
        Ok(text)
    } else {
        std::fs::read_to_string(Path::new(source))
            .map_err(|e| CliError::usage(format!("cannot read {source}: {}", e.kind())))
    }
}

/// The version of a resource, from the `ETag` of a read, for the `If-Match` of the write.
pub async fn read_version(client: &Client, path: &str) -> Result<u64, CliError> {
    let (_, meta) = client.admin().get(path).await?;
    meta.version
        .ok_or_else(|| CliError::other("the gateway sent no version for the resource"))
}

pub fn write_opts_with_key() -> WriteOptions {
    WriteOptions {
        if_match: None,
        idempotency_key: Some(litellm_client::IdempotencyKey::new_random()),
    }
}

/// Runs the parsed command.
pub async fn run(cli: Cli, env: Box<dyn EnvSource>) -> Result<(), CliError> {
    if let Command::Completion(args) = &cli.command {
        completion::write(args.shell, &mut std::io::stdout().lock());
        return Ok(());
    }
    let ctx = Ctx::new(&cli, env)?;
    match cli.command {
        Command::Login(args) => auth::login(&ctx, &args).await,
        Command::Logout => auth::logout(&ctx).await,
        Command::Whoami => auth::whoami(&ctx).await,
        Command::Auth(command) => auth::run(&ctx, command).await,
        Command::Config(command) => config::run(&ctx, command),
        Command::Keys(command) => keys::run(&ctx, command).await,
        Command::Models(command) => models::run_models(&ctx, command).await,
        Command::ModelGroups(command) => models::run_groups(&ctx, command).await,
        Command::Teams(command) => tenancy::run(&ctx, "teams", command).await,
        Command::Users(command) => tenancy::run(&ctx, "users", command).await,
        Command::Orgs(command) => tenancy::run(&ctx, "organizations", command).await,
        Command::Credentials(command) => tenancy::run_credentials(&ctx, command).await,
        Command::Http(args) => http::run(&ctx, args).await,
        Command::Claude(args) => agents::run(&ctx, agents::Agent::Claude, args).await,
        Command::Codex(args) => agents::run(&ctx, agents::Agent::Codex, args).await,
        Command::Opencode(args) => agents::run(&ctx, agents::Agent::Opencode, args).await,
        Command::Pi(args) => agents::run(&ctx, agents::Agent::Pi, args).await,
        Command::Configure(args) => configure::configure(&ctx, &args).await,
        Command::Reconfigure(args) => configure::configure(&ctx, &args).await,
        Command::Unconfigure(args) => configure::unconfigure(&ctx, &args),
        Command::Up(args) => updown::up(&ctx, &args).await,
        Command::Down => updown::down(&ctx),
        Command::Statusline(args) => statusline::run(&ctx, &args).await,
        Command::Debug(command) => debug::run(&ctx, command).await,
        Command::Admin(command) => admin::run(&ctx, command).await,
        Command::Autoroute(command) => autoroute::run(&ctx, command).await,
        Command::Completion(_) => Ok(()),
        Command::Chat(args) => chat::run(&ctx, args).await,
    }
}
