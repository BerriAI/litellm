use clap::{Args, Subcommand};

use super::Ctx;
use crate::exit::CliError;
use crate::oauth::{self, AuthError, DeviceStart};
use crate::store::{CredentialStore, StoredCredentials};

#[derive(Debug, Args)]
pub struct LoginArgs {
    /// Use the device code flow, for machines without a browser (SSH sessions).
    #[arg(long)]
    pub device: bool,
}

#[derive(Debug, Subcommand)]
pub enum AuthCommand {
    /// Print the access token to standard output. The only command that does.
    PrintToken,
}

/// Opens `url` with the platform's opener. A failure only means the user has to open the URL
/// printed on standard error themselves.
fn open_browser(url: &str) -> bool {
    let opener = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    std::process::Command::new(opener)
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn show_authorize_url(url: &str) {
    eprintln!("Opening the browser to log in. If it does not open, visit:\n{url}");
    open_browser(url);
}

fn show_device(start: &DeviceStart) {
    eprintln!(
        "Open {} and enter the code {}",
        start.verification_uri, start.user_code
    );
}

pub async fn login(ctx: &Ctx, args: &LoginArgs) -> Result<(), CliError> {
    let base = ctx.base()?.clone();
    let client = ctx.anonymous_client()?;
    let discovery = oauth::discover(&client).await?;
    let mut creds: StoredCredentials = if args.device {
        oauth::login_device(&client, &base, &discovery, &show_device).await?
    } else {
        oauth::login_loopback(&client, &base, &discovery, &show_authorize_url).await?
    };
    ctx.store.save(&ctx.profile_name, &creds)?;
    ctx.config.update(&ctx.profile_name, |profile| {
        profile.base_url = Some(base.clone());
        Ok(())
    })?;
    let authed = ctx.client_with_key(creds.access_token.clone())?;
    if let Ok((me, _)) = authed.admin().get("/admin/v1/me").await {
        creds.subject = me
            .get("user_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        ctx.store.save(&ctx.profile_name, &creds)?;
    }
    eprintln!("Logged in to {base} as profile `{}`.", ctx.profile_name);
    Ok(())
}

pub async fn logout(ctx: &Ctx) -> Result<(), CliError> {
    let Some(creds) = ctx.store.load(&ctx.profile_name)? else {
        eprintln!("Not logged in.");
        return Ok(());
    };
    let base = ctx.base()?.clone();
    let client = ctx.anonymous_client()?;
    let token = creds.refresh_token.as_ref().unwrap_or(&creds.access_token);
    let revoked = match oauth::discover(&client).await {
        Ok(discovery) => oauth::revoke(&client, &base, &discovery, token).await,
        Err(error) => Err(error),
    };
    // The local credentials go either way: a gateway that cannot be reached must not keep a
    // logged-out user's tokens on disk.
    ctx.store.delete(&ctx.profile_name)?;
    match revoked {
        Ok(()) => eprintln!("Logged out."),
        Err(error) => eprintln!(
            "Logged out locally; the gateway could not revoke the token ({error}). It expires on its own."
        ),
    }
    Ok(())
}

pub async fn whoami(ctx: &Ctx) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    let (me, _) = client.admin().get("/admin/v1/me").await?;
    ctx.print(&me)
}

pub async fn run(ctx: &Ctx, command: AuthCommand) -> Result<(), CliError> {
    match command {
        AuthCommand::PrintToken => print_token(ctx).await,
    }
}

async fn print_token(ctx: &Ctx) -> Result<(), CliError> {
    // Resolving the client refreshes an expired login; the token is then read back from the store.
    ctx.admin_client().await?;
    let creds = ctx
        .store
        .load(&ctx.profile_name)?
        .ok_or(AuthError::NotLoggedIn)
        .map_err(CliError::from)?;
    println!("{}", creds.access_token.expose());
    Ok(())
}
