//! Workspace snapshots and file changes (design §8.23.6): sha256 per regular file, symlinks never
//! followed, a fixed set of directories skipped, files over 50 MiB left out, text diffs only up to
//! 256 KiB, and at most 16 MiB of "before" content read per turn.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use litellm_domain::sandbox::harness_wire::{FileChangeKind, HarnessEventWire};
use sha2::{Digest, Sha256};
use similar::TextDiff;

pub const SKIP_DIRS: [&str; 8] = [
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
];
pub const MAX_FILE_BYTES: u64 = 50 * 1024 * 1024;
pub const MAX_DIFF_BYTES: usize = 256 * 1024;
pub const MAX_CAPTURE_BYTES: usize = 16 * 1024 * 1024;
const HASH_CHUNK: usize = 1024 * 1024;
const NO_NEWLINE: &str = "\\ No newline at end of file\n";

pub type Snapshot = BTreeMap<String, String>;
pub type Contents = BTreeMap<String, Vec<u8>>;

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0u8; HASH_CHUNK];
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        hasher.update(chunk.get(..read).unwrap_or_default());
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn relative(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let parts: Option<Vec<&str>> = rel
        .components()
        .map(|c| match c {
            Component::Normal(part) => part.to_str(),
            _ => None,
        })
        .collect();
    Some(parts?.join("/"))
}

/// Hashes every regular file under `root`. Blocking.
pub fn snapshot(root: &Path) -> std::io::Result<Snapshot> {
    let mut out = Snapshot::new();
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                let skipped = entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| SKIP_DIRS.contains(&name));
                if !skipped {
                    stack.push(path);
                }
                continue;
            }
            if !meta.is_file() || meta.len() > MAX_FILE_BYTES {
                continue;
            }
            let (Some(rel), Ok(digest)) = (relative(root, &path), hash_file(&path)) else {
                continue;
            };
            out.insert(rel, digest);
        }
    }
    Ok(out)
}

pub fn as_text(data: &[u8]) -> Option<&str> {
    if data.len() > MAX_DIFF_BYTES || data.contains(&0) {
        return None;
    }
    std::str::from_utf8(data).ok()
}

/// The text files a "modified" or "deleted" diff will need, read before the turn. Every byte read
/// counts toward the 16 MiB budget, kept or not. Blocking.
pub fn capture_text_contents(root: &Path, before: &Snapshot) -> Contents {
    let mut out = Contents::new();
    let mut total = 0usize;
    for path in before.keys() {
        if total >= MAX_CAPTURE_BYTES {
            break;
        }
        let Ok(data) = std::fs::read(root.join(path)) else {
            continue;
        };
        total = total.saturating_add(data.len());
        if as_text(&data).is_some() {
            out.insert(path.clone(), data);
        }
    }
    out
}

pub fn unified_diff(path: &str, old: Option<&str>, new: Option<&str>) -> String {
    let from = old.map_or_else(|| "/dev/null".to_owned(), |_| format!("a/{path}"));
    let to = new.map_or_else(|| "/dev/null".to_owned(), |_| format!("b/{path}"));
    let diff = TextDiff::from_lines(old.unwrap_or_default(), new.unwrap_or_default());
    let unified = diff.unified_diff();
    let mut out = String::new();
    for (index, hunk) in unified.iter_hunks().enumerate() {
        if index == 0 {
            out.push_str(&format!("--- {from}\n+++ {to}\n"));
        }
        out.push_str(&format!("{}\n", hunk.header()));
        for change in hunk.iter_changes() {
            out.push_str(&format!("{}{}", change.tag(), change.value()));
            if change.missing_newline() {
                out.push('\n');
                out.push_str(NO_NEWLINE);
            }
        }
    }
    out
}

fn diff_for(
    root: &Path,
    path: &str,
    kind: FileChangeKind,
    before: &Contents,
) -> Option<String> {
    let old_bytes = before.get(path);
    let old = old_bytes.and_then(|b| as_text(b));
    if kind == FileChangeKind::Deleted {
        return old.map(|text| unified_diff(path, Some(text), None));
    }
    let new_bytes = std::fs::read(root.join(path)).ok()?;
    let new = as_text(&new_bytes)?;
    match kind {
        FileChangeKind::Modified => {
            let old = old?;
            Some(unified_diff(path, Some(old), Some(new)))
        }
        _ => Some(unified_diff(path, None, Some(new))),
    }
}

/// One `FileChange` event per changed path, sorted by path. Blocking.
pub fn file_changes(
    root: &Path,
    before: &Snapshot,
    after: &Snapshot,
    contents: &Contents,
) -> Vec<HarnessEventWire> {
    let mut paths: Vec<&String> = before.keys().chain(after.keys()).collect();
    paths.sort();
    paths.dedup();
    paths
        .into_iter()
        .filter_map(|path| {
            let kind = match (before.get(path), after.get(path)) {
                (None, Some(_)) => FileChangeKind::Created,
                (Some(_), None) => FileChangeKind::Deleted,
                (Some(a), Some(b)) if a != b => FileChangeKind::Modified,
                _ => return None,
            };
            Some(HarnessEventWire::FileChange {
                path: path.clone(),
                kind,
                diff: diff_for(root, path, kind, contents),
            })
        })
        .collect()
}
