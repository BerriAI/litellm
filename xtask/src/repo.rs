//! Repository discovery: workspace root and git-backed file listings.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::XtaskError;

/// Which set of repository files to list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileSet {
    /// Tracked files plus untracked files not ignored by git, minus tracked files deleted
    /// from the working tree (there is nothing on disk to scan).
    Tracked,
    /// Files staged for commit (added, copied, modified, renamed).
    Staged,
}

/// Locates the workspace root at runtime via `cargo metadata`, starting from
/// `CARGO_MANIFEST_DIR` when set (as under `cargo run`) or the current directory.
pub fn workspace_root() -> Result<PathBuf, XtaskError> {
    let mut cmd = Command::new("cargo");
    cmd.args([
        "metadata",
        "--no-deps",
        "--offline",
        "--format-version",
        "1",
    ]);
    if let Some(dir) = std::env::var_os("CARGO_MANIFEST_DIR") {
        cmd.current_dir(dir);
    }
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(XtaskError::Metadata(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let metadata: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    metadata
        .get("workspace_root")
        .and_then(serde_json::Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| XtaskError::Metadata("missing `workspace_root` field".to_owned()))
}

/// Lists repository files (relative to `root`) from git.
pub fn list_files(root: &Path, set: FileSet) -> Result<Vec<PathBuf>, XtaskError> {
    match set {
        FileSet::Tracked => {
            let deleted: BTreeSet<PathBuf> = git_paths(root, &["ls-files", "-z", "--deleted"])?
                .into_iter()
                .collect();
            let mut files = git_paths(
                root,
                &[
                    "ls-files",
                    "-z",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                ],
            )?;
            files.retain(|path| !deleted.contains(path));
            Ok(files)
        }
        FileSet::Staged => git_paths(
            root,
            &[
                "diff",
                "--cached",
                "--name-only",
                "-z",
                "--diff-filter=ACMR",
            ],
        ),
    }
}

/// Runs a NUL-separated git listing in `root`.
fn git_paths(root: &Path, args: &[&str]) -> Result<Vec<PathBuf>, XtaskError> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()?;
    if !out.status.success() {
        return Err(XtaskError::Git {
            status: out.status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        });
    }
    let stdout = String::from_utf8(out.stdout)?;
    Ok(stdout
        .split('\0')
        .filter(|name| !name.is_empty())
        .map(PathBuf::from)
        .collect())
}
