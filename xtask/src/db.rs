//! Namespaced test-database naming plus `createdb`/`dropdb` wrappers. Only databases whose
//! names match `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` may ever be created or
//! dropped, so shared PostgreSQL instances are never touched beyond this namespace.

use std::path::Path;
use std::process::Command;

use sha2::{Digest, Sha256};
use url::Url;

use crate::XtaskError;

const PREFIX: &str = "litellm_rust_";
const TAG_LEN: usize = 8;
const ULID_LEN: usize = 26;

/// Which owned database a name refers to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DbKind {
    /// Long-lived development database.
    Dev,
    /// Template database holding the applied schema.
    Template,
    /// Per-test database cloned from the template (or empty).
    Case(ulid::Ulid),
}

/// First 8 hex digits of the SHA-256 of the canonical absolute workspace path.
pub fn workspace_tag(root: &Path) -> Result<String, XtaskError> {
    let canonical = std::fs::canonicalize(root)?;
    let digest = Sha256::digest(canonical.as_os_str().as_encoded_bytes());
    Ok(hex::encode(digest).chars().take(TAG_LEN).collect())
}

/// Database name for `kind` in the workspace identified by `tag`.
pub fn owned_db_name(tag: &str, kind: &DbKind) -> String {
    match kind {
        DbKind::Dev => format!("{PREFIX}{tag}_dev"),
        DbKind::Template => format!("{PREFIX}{tag}_tpl"),
        DbKind::Case(id) => format!("{PREFIX}{tag}_t_{}", id.to_string().to_lowercase()),
    }
}

/// Refuses every name outside the owned namespace.
pub fn assert_owned_name(name: &str) -> Result<(), XtaskError> {
    if is_owned_name(name) {
        Ok(())
    } else {
        Err(XtaskError::ForeignDatabase(name.to_owned()))
    }
}

fn is_owned_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(PREFIX) else {
        return false;
    };
    let Some((tag, kind)) = rest.split_once('_') else {
        return false;
    };
    let tag_ok =
        tag.len() == TAG_LEN && tag.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    let kind_ok = match kind {
        "dev" | "tpl" => true,
        _ => kind.strip_prefix("t_").is_some_and(|id| {
            id.len() == ULID_LEN && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'z'))
        }),
    };
    tag_ok && kind_ok
}

/// An owned database reached through a maintenance-database admin URL.
#[derive(Debug, Clone)]
pub struct DbTarget {
    /// Admin URL pointing at the dedicated maintenance database.
    pub admin_url: Url,
    /// Owned database name.
    pub name: String,
}

impl DbTarget {
    /// The admin URL with its database replaced by `name`; the query (`host`, `port`, ...) is kept.
    pub fn url(&self) -> Url {
        let mut url = self.admin_url.clone();
        url.set_path(&format!("/{}", self.name));
        url
    }
}

/// `createdb --maintenance-db=<admin> [-T template] <name>`.
pub fn create(target: &DbTarget, template: Option<&str>) -> Result<(), XtaskError> {
    assert_owned_name(&target.name)?;
    let mut cmd = Command::new("createdb");
    cmd.arg(format!("--maintenance-db={}", target.admin_url));
    if let Some(tpl) = template {
        assert_owned_name(tpl)?;
        cmd.args(["-T", tpl]);
    }
    cmd.arg(&target.name);
    run(cmd, "createdb")
}

/// `dropdb --if-exists --force --maintenance-db=<admin> <name>`.
pub fn drop(target: &DbTarget) -> Result<(), XtaskError> {
    assert_owned_name(&target.name)?;
    let mut cmd = Command::new("dropdb");
    cmd.args(["--if-exists", "--force"])
        .arg(format!("--maintenance-db={}", target.admin_url))
        .arg(&target.name);
    run(cmd, "dropdb")
}

fn run(mut cmd: Command, program: &'static str) -> Result<(), XtaskError> {
    let out = cmd.output()?;
    if out.status.success() {
        return Ok(());
    }
    Err(XtaskError::Command {
        program,
        status: out.status.code().unwrap_or(-1),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}
