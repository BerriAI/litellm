use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{SettingsError, io_error};
use crate::store::write_private;

/// Backups kept per settings file; older ones are deleted.
pub const BACKUPS_KEPT: usize = 5;
const BACKUP_MARKER: &str = ".litellm-";

/// What a key held before we wrote it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyBefore {
    Absent,
    Value(Value),
    /// A secret: the value is only in the backup file, never in the record.
    InBackup,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Touched {
    pub path: Vec<String>,
    pub before: KeyBefore,
    /// SHA-256 of the value we wrote, to tell later user edits from our own value.
    pub written_digest: String,
}

/// The undo record of one edited file. It holds no secret.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoRecord {
    pub file: PathBuf,
    /// The backup taken before the first edit; absent when the file did not exist.
    pub backup: Option<PathBuf>,
    pub touched: Vec<Touched>,
    pub created_at: u64,
}

pub fn record_path(dir: &Path, name: &str) -> PathBuf {
    dir.join("undo").join(format!("{name}.json"))
}

pub fn load(dir: &Path, name: &str) -> Result<Option<UndoRecord>, SettingsError> {
    let path = record_path(dir, name);
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| SettingsError::Undo(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_error(&path, &e)),
    }
}

pub fn save(dir: &Path, name: &str, record: &UndoRecord) -> Result<(), SettingsError> {
    let path = record_path(dir, name);
    let text = serde_json::to_vec_pretty(record).map_err(|e| SettingsError::Undo(e.to_string()))?;
    write_private(&path, &text).map_err(|e| SettingsError::Undo(e.to_string()))
}

pub fn delete(dir: &Path, name: &str) -> Result<(), SettingsError> {
    let path = record_path(dir, name);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_error(&path, &e)),
    }
}

/// Fails when an existing `file` cannot be written, so that a read-only target is refused before
/// any backup or undo record is made. A file that does not exist has nothing to protect.
pub fn ensure_writable(file: &Path) -> Result<(), SettingsError> {
    if !file.exists() {
        return Ok(());
    }
    std::fs::OpenOptions::new()
        .write(true)
        .open(file)
        .map(drop)
        .map_err(|e| io_error(file, &e))
}

/// Copies `file` to `<file>.litellm-<stamp>.bak` (same mode as the original) and trims the older
/// backups to [`BACKUPS_KEPT`]. A file that does not exist has nothing to back up.
pub fn backup(file: &Path, stamp: u64) -> Result<Option<PathBuf>, SettingsError> {
    if !file.exists() {
        return Ok(None);
    }
    let name = file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let target = file.with_file_name(format!("{name}{BACKUP_MARKER}{stamp}.bak"));
    std::fs::copy(file, &target).map_err(|e| io_error(&target, &e))?;
    trim_backups(file, &name)?;
    Ok(Some(target))
}

fn trim_backups(file: &Path, name: &str) -> Result<(), SettingsError> {
    let Some(dir) = file.parent() else {
        return Ok(());
    };
    let prefix = format!("{name}{BACKUP_MARKER}");
    let mut backups: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .map_err(|e| io_error(dir, &e))?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let file_name = entry.file_name().to_string_lossy().into_owned();
            let stamp = file_name
                .strip_prefix(&prefix)?
                .strip_suffix(".bak")?
                .parse()
                .ok()?;
            Some((stamp, entry.path()))
        })
        .collect();
    backups.sort();
    let excess = backups.len().saturating_sub(BACKUPS_KEPT);
    for (_, path) in backups.into_iter().take(excess) {
        std::fs::remove_file(&path).map_err(|e| io_error(&path, &e))?;
    }
    Ok(())
}

/// Writes `text` over `file`, keeping its mode (a new file is created at 0600).
pub fn write_settings(file: &Path, text: &str) -> Result<(), SettingsError> {
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| io_error(dir, &e))?;
    }
    #[cfg(unix)]
    {
        use std::io::Write as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut handle = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(file)
            .map_err(|e| io_error(file, &e))?;
        handle
            .write_all(text.as_bytes())
            .map_err(|e| io_error(file, &e))
    }
    #[cfg(not(unix))]
    {
        std::fs::write(file, text).map_err(|e| io_error(file, &e))
    }
}
