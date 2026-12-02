use std::io::Write as _;
use std::path::PathBuf;

use clap::Args;
use tokio::signal::unix::{SignalKind, signal};

use super::Ctx;
use super::agents::{Agent, ensure_integration_key};
use super::configure::{apply_claude, restore_claude};
use crate::exit::CliError;
use crate::oauth::now_seconds;
use crate::settings::claude::ClaudePatch;
use crate::settings::undo;

const LOCK_FILE: &str = "up.lock";
const RECORD: &str = "up";

#[derive(Debug, Args)]
pub struct UpArgs {
    /// The model or router profile Claude Code asks for.
    #[arg(long)]
    pub model: Option<String>,
}

fn lock_path(ctx: &Ctx) -> PathBuf {
    ctx.config.dir().join(LOCK_FILE)
}

/// Whether process `pid` exists (`kill -0`). A permission refusal still means it exists.
fn is_alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn lock_pid(text: &str) -> Option<u32> {
    text.lines()
        .next()?
        .strip_prefix("pid=")?
        .trim()
        .parse()
        .ok()
}

/// Takes the lock by creating the file exclusively, so two terminals cannot both run `up`.
fn take_lock(ctx: &Ctx) -> Result<(), CliError> {
    let path = lock_path(ctx);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let body = format!("pid={}\nstarted={}\n", std::process::id(), now_seconds());
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    match options.open(&path) {
        Ok(mut file) => {
            file.write_all(body.as_bytes())?;
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let holder = std::fs::read_to_string(&path)
                .ok()
                .and_then(|t| lock_pid(&t));
            match holder {
                Some(pid) if is_alive(pid) => Err(CliError::usage(format!(
                    "`litellm up` is already running (pid {pid})"
                ))),
                _ => Err(CliError::usage(
                    "a crashed `litellm up` left its changes behind; run `litellm down` first",
                )),
            }
        }
        Err(e) => Err(e.into()),
    }
}

fn release_lock(ctx: &Ctx) -> Result<(), CliError> {
    match std::fs::remove_file(lock_path(ctx)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Points Claude Code at the gateway and undoes it when this process is told to stop (SIGINT,
/// SIGTERM or SIGHUP) or the wait ends. A kill that cannot be caught leaves the record and the
/// lock behind; `litellm down` recovers from them.
pub async fn up(ctx: &Ctx, args: &UpArgs) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    let key = ensure_integration_key(ctx, &client, Agent::Claude.name()).await?;
    let mut sigint = signal(SignalKind::interrupt())?;
    let mut sigterm = signal(SignalKind::terminate())?;
    let mut sighup = signal(SignalKind::hangup())?;
    take_lock(ctx)?;
    let patch = ClaudePatch {
        base_url: ctx.base()?.as_str().trim_end_matches('/').to_owned(),
        token: key,
        model: args.model.clone(),
        statusline_command: None,
    };
    if let Err(error) = apply_claude(ctx, RECORD, &patch) {
        release_lock(ctx)?;
        return Err(error);
    }
    eprintln!("Claude Code points at the gateway until you press Ctrl-C.");
    tokio::select! {
        _ = sigint.recv() => {}
        _ = sigterm.recv() => {}
        _ = sighup.recv() => {}
    }
    let kept = restore_claude(ctx, RECORD)?;
    for key in kept {
        eprintln!("kept `{key}`: it was changed while `up` ran");
    }
    release_lock(ctx)
}

/// Restores what a crashed `up` left. A live `up` is never touched.
pub fn down(ctx: &Ctx) -> Result<(), CliError> {
    let lock = std::fs::read_to_string(lock_path(ctx)).ok();
    if let Some(pid) = lock.as_deref().and_then(lock_pid) {
        if is_alive(pid) {
            return Err(CliError::usage(format!(
                "`litellm up` is still running (pid {pid}); stop it first (Ctrl-C)"
            )));
        }
    }
    if undo::load(ctx.config.dir(), RECORD)
        .map_err(|e| CliError::other(e.to_string()))?
        .is_none()
    {
        release_lock(ctx)?;
        eprintln!("Nothing to undo.");
        return Ok(());
    }
    for key in restore_claude(ctx, RECORD)? {
        eprintln!("kept `{key}`: it was changed after `up` wrote it");
    }
    release_lock(ctx)?;
    eprintln!("Restored the settings that `litellm up` changed.");
    Ok(())
}
