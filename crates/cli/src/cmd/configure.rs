use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};

use super::Ctx;
use super::agents::{Agent, ensure_integration_key};
use super::statusline::CODEX_HOOK_COMMAND;
use crate::exit::CliError;
use crate::oauth::now_seconds;
use crate::settings::claude::{ClaudePatch, merge, unmerge};
use crate::settings::codex::{CodexPatch, edit, unedit};
use crate::settings::undo::{self, UndoRecord};
use crate::store::write_private;

const HOME_VAR: &str = "HOME";
const CODEX_HOME_VAR: &str = "CODEX_HOME";
const CODEX_ENV_KEY: &str = "LITELLM_API_KEY";
const STATUSLINE_COMMAND: &str = "litellm statusline --claude";

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Tool {
    Claude,
    Codex,
}

#[derive(Debug, Args)]
pub struct ConfigureArgs {
    pub tool: Tool,
    /// Also install the status line (Claude Code) or the Stop hook (Codex).
    #[arg(long)]
    pub statusline: bool,
}

fn home_file(ctx: &Ctx, parts: &[&str]) -> Result<PathBuf, CliError> {
    let home = ctx
        .env
        .var(HOME_VAR)
        .ok_or_else(|| CliError::usage("HOME is not set"))?;
    Ok(parts
        .iter()
        .fold(PathBuf::from(home), |p, part| p.join(part)))
}

pub fn claude_settings_path(ctx: &Ctx) -> Result<PathBuf, CliError> {
    home_file(ctx, &[".claude", "settings.json"])
}

/// `$CODEX_HOME/config.toml` as Codex reads it, else `~/.codex/config.toml`.
pub fn codex_config_path(ctx: &Ctx) -> Result<PathBuf, CliError> {
    match ctx.env.var(CODEX_HOME_VAR) {
        Some(dir) => Ok(PathBuf::from(dir).join("config.toml")),
        None => home_file(ctx, &[".codex", "config.toml"]),
    }
}

fn read_or_empty(path: &Path) -> Result<String, CliError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(CliError::other(format!(
            "cannot read {}: {}",
            path.display(),
            e.kind()
        ))),
    }
}

pub fn settings_error(error: crate::settings::SettingsError) -> CliError {
    CliError::other(error.to_string())
}

/// The first backup of a file (taken before our first edit) lives with the undo records, with
/// the mode of the original, and is never rotated away. It is where a secret that was there
/// before us can be read back from.
fn keep_original(
    dir: &Path,
    name: &str,
    file: &Path,
    earlier: Option<&UndoRecord>,
) -> Result<Option<PathBuf>, CliError> {
    if let Some(record) = earlier {
        return Ok(record.backup.clone());
    }
    if !file.exists() {
        return Ok(None);
    }
    let copy = undo::record_path(dir, name).with_extension("original");
    let bytes = std::fs::read(file)
        .map_err(|e| CliError::other(format!("cannot read {}: {}", file.display(), e.kind())))?;
    write_private(&copy, &bytes)?;
    let permissions = std::fs::metadata(file)
        .map_err(|e| CliError::other(format!("cannot stat {}: {}", file.display(), e.kind())))?
        .permissions();
    std::fs::set_permissions(&copy, permissions)
        .map_err(|e| CliError::other(format!("cannot set the backup mode: {}", e.kind())))?;
    Ok(Some(copy))
}

/// Saves the undo record before the settings are written: a kill between the two leaves a record
/// that `litellm down` or `unconfigure` undoes (a key not yet written is left as it is). A
/// refused write puts the earlier record back.
fn write_recorded(
    dir: &Path,
    name: &str,
    text: &str,
    record: &UndoRecord,
    earlier: Option<&UndoRecord>,
) -> Result<(), CliError> {
    undo::save(dir, name, record).map_err(settings_error)?;
    if let Err(error) = undo::write_settings(&record.file, text) {
        match earlier {
            Some(earlier) => undo::save(dir, name, earlier),
            None => undo::delete(dir, name),
        }
        .map_err(settings_error)?;
        return Err(settings_error(error));
    }
    Ok(())
}

/// Writes the gateway into Claude Code's settings and records how to undo it under `record`.
pub fn apply_claude(ctx: &Ctx, record: &str, patch: &ClaudePatch) -> Result<(), CliError> {
    let file = claude_settings_path(ctx)?;
    let dir = ctx.config.dir();
    let earlier = undo::load(dir, record).map_err(settings_error)?;
    let existing = read_or_empty(&file)?;
    // Parsing and merging come first: a settings file that is not valid JSON aborts here, with
    // nothing written and no backup made.
    let (text, touched) =
        merge(&file, &existing, earlier.as_ref(), patch).map_err(settings_error)?;
    undo::ensure_writable(&file).map_err(settings_error)?;
    let now = now_seconds();
    undo::backup(&file, now).map_err(settings_error)?;
    let original = keep_original(dir, record, &file, earlier.as_ref())?;
    let undo_record = UndoRecord {
        file,
        backup: original,
        touched,
        created_at: earlier.as_ref().map_or(now, |e| e.created_at),
    };
    write_recorded(dir, record, &text, &undo_record, earlier.as_ref())
}

/// Undoes `apply_claude`. Returns the keys left alone because they changed since.
pub fn restore_claude(ctx: &Ctx, record_name: &str) -> Result<Vec<String>, CliError> {
    let dir = ctx.config.dir();
    let record = undo::load(dir, record_name)
        .map_err(settings_error)?
        .ok_or_else(|| CliError::usage("there is nothing to undo"))?;
    let current = read_or_empty(&record.file)?;
    let backup_text = match &record.backup {
        Some(path) => read_or_empty(path)?,
        None => String::new(),
    };
    let (text, kept) =
        unmerge(&record.file, &current, &record, &backup_text).map_err(settings_error)?;
    undo::write_settings(&record.file, &text).map_err(settings_error)?;
    undo::delete(dir, record_name).map_err(settings_error)?;
    if let Some(path) = &record.backup {
        std::fs::remove_file(path).ok();
    }
    Ok(kept)
}

fn report_kept(kept: &[String]) {
    for key in kept {
        eprintln!("kept `{key}`: it was changed after it was configured");
    }
}

pub async fn configure(ctx: &Ctx, args: &ConfigureArgs) -> Result<(), CliError> {
    match args.tool {
        Tool::Claude => {
            let client = ctx.admin_client().await?;
            let key = ensure_integration_key(ctx, &client, Agent::Claude.name()).await?;
            let patch = ClaudePatch {
                base_url: ctx.base()?.as_str().trim_end_matches('/').to_owned(),
                token: key,
                model: None,
                statusline_command: args.statusline.then(|| STATUSLINE_COMMAND.to_owned()),
            };
            apply_claude(ctx, "claude", &patch)?;
            eprintln!("Claude Code now uses the gateway. Undo with `litellm unconfigure claude`.");
            Ok(())
        }
        Tool::Codex => {
            let file = codex_config_path(ctx)?;
            let dir = ctx.config.dir();
            let earlier = undo::load(dir, "codex").map_err(settings_error)?;
            let existing = read_or_empty(&file)?;
            let patch = CodexPatch {
                base_url: format!("{}/v1", ctx.base()?.as_str().trim_end_matches('/')),
                env_key: CODEX_ENV_KEY.to_owned(),
                stop_hook_command: args.statusline.then(|| CODEX_HOOK_COMMAND.to_owned()),
            };
            let (text, touched) =
                edit(&existing, earlier.as_ref(), &patch).map_err(settings_error)?;
            let hook_kept_back = args.statusline
                && !touched
                    .iter()
                    .any(|t| t.path.first().is_some_and(|p| p == "hooks"));
            undo::ensure_writable(&file).map_err(settings_error)?;
            let now = now_seconds();
            undo::backup(&file, now).map_err(settings_error)?;
            let original = keep_original(dir, "codex", &file, earlier.as_ref())?;
            let record = UndoRecord {
                file,
                backup: original,
                touched,
                created_at: earlier.as_ref().map_or(now, |e| e.created_at),
            };
            write_recorded(dir, "codex", &text, &record, earlier.as_ref())?;
            eprintln!(
                "Codex now uses the gateway. Provide the key in {CODEX_ENV_KEY} (see `litellm keys create`). Undo with `litellm unconfigure codex`."
            );
            if hook_kept_back {
                eprintln!("Your Codex config already declares hooks; the Stop hook was not added.");
            }
            Ok(())
        }
    }
}

pub fn unconfigure(ctx: &Ctx, args: &ConfigureArgs) -> Result<(), CliError> {
    match args.tool {
        Tool::Claude => {
            report_kept(&restore_claude(ctx, "claude")?);
            Ok(())
        }
        Tool::Codex => {
            let dir = ctx.config.dir();
            let record = undo::load(dir, "codex")
                .map_err(settings_error)?
                .ok_or_else(|| CliError::usage("there is nothing to undo"))?;
            let current = read_or_empty(&record.file)?;
            let (text, kept) = unedit(&current, &record).map_err(settings_error)?;
            undo::write_settings(&record.file, &text).map_err(settings_error)?;
            undo::delete(dir, "codex").map_err(settings_error)?;
            if let Some(path) = &record.backup {
                std::fs::remove_file(path).ok();
            }
            report_kept(&kept);
            Ok(())
        }
    }
}
