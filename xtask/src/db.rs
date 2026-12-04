//! Namespaced test-database naming plus `createdb`/`dropdb` wrappers. Only databases whose
//! names match `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` may ever be created or
//! dropped, so shared PostgreSQL instances are never touched beyond this namespace.

use std::path::Path;
use std::process::Command;

use sha2::{Digest, Sha256};
use url::Url;

use crate::XtaskError;

const PG_ADMIN_VAR: &str = "LITELLM_TEST_PG_ADMIN_URL";
const SCHEMA_PATH: &str = "scripts/schema.sql";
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

/// Whether `name` is an owned per-test case database (`litellm_rust_<tag>_t_<ulid>`).
pub fn is_case_name(name: &str) -> bool {
    is_owned_name(name) && name.contains("_t_")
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

/// Ends this role's other sessions on `target`, then `dropdb --if-exists`.
///
/// `dropdb --force` is not used: it signals every backend attached to the database and fails
/// with `permission denied to terminate process` as soon as one has no advertised role (an
/// autovacuum worker, a session still starting up) while the owned-database role is neither
/// superuser nor `pg_signal_backend` (seen in the PostgreSQL log: each leaked case database
/// carries that error). A plain `DROP DATABASE` itself cancels autovacuum workers and waits for
/// exiting sessions, so only the sessions this role may terminate are ended explicitly.
pub fn drop(target: &DbTarget) -> Result<(), XtaskError> {
    assert_owned_name(&target.name)?;
    // `assert_owned_name` limits the name to `[0-9a-z_]`, so it is safe inside a SQL literal.
    let terminate = format!(
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
         WHERE datname = '{}' AND usename = current_user AND pid <> pg_backend_pid()",
        target.name
    );
    let mut cmd = Command::new("psql");
    cmd.args(["-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c"])
        .arg(terminate)
        .arg(target.admin_url.as_str());
    run(cmd, "psql")?;
    let mut cmd = Command::new("dropdb");
    cmd.arg("--if-exists")
        .arg(format!("--maintenance-db={}", target.admin_url))
        .arg(&target.name);
    run(cmd, "dropdb")
}

/// Names of the owned per-test case databases (`litellm_rust_<tag>_t_<ulid>`) of the workspace
/// tagged `tag`, read from `pg_database` through the maintenance database at `admin_url`.
pub fn list_case_databases(admin_url: &Url, tag: &str) -> Result<Vec<String>, XtaskError> {
    let mut cmd = Command::new("psql");
    cmd.args(["-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c"])
        .arg("SELECT datname FROM pg_database WHERE datname LIKE 'litellm\\_rust\\_%'")
        .arg(admin_url.as_str());
    let listed = output(cmd, "psql")?;
    let prefix = format!("{PREFIX}{tag}_t_");
    Ok(listed
        .lines()
        .map(str::trim)
        .filter(|name| name.starts_with(&prefix) && is_case_name(name))
        .map(str::to_owned)
        .collect())
}

fn run(cmd: Command, program: &'static str) -> Result<(), XtaskError> {
    output(cmd, program).map(|_| ())
}

/// Runs `cmd` and returns its stdout, or its exit status and stderr when it fails.
fn output(mut cmd: Command, program: &'static str) -> Result<String, XtaskError> {
    let out = cmd.output()?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    Err(XtaskError::Command {
        program,
        status: out.status.code().unwrap_or(-1),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

/// Hex SHA-256 of the bytes of `scripts/schema.sql`.
pub fn schema_sha256(root: &Path) -> Result<String, XtaskError> {
    Ok(hex::encode(Sha256::digest(std::fs::read(
        root.join(SCHEMA_PATH),
    )?)))
}

/// Drops and recreates `target`, then applies `scripts/schema.sql` in one transaction with
/// its hash recorded in `schema_meta`.
pub fn reset(root: &Path, target: &DbTarget) -> Result<(), XtaskError> {
    assert_owned_name(&target.name)?;
    let hash = schema_sha256(root)?;
    drop(target)?;
    create(target, None)?;
    let mut cmd = Command::new("psql");
    cmd.args(["-X", "-q", "-1", "-v", "ON_ERROR_STOP=1", "-v"])
        .arg(format!("schema_sha256={hash}"))
        .arg("-f")
        .arg(root.join(SCHEMA_PATH))
        .arg(target.url().as_str());
    run(cmd, "psql")
}

/// The owned database of `kind` for the workspace at `root`, reached through the admin URL in
/// `LITELLM_TEST_PG_ADMIN_URL`.
pub fn target_from_env(root: &Path, kind: &DbKind) -> Result<DbTarget, XtaskError> {
    let raw = std::env::var(PG_ADMIN_VAR).map_err(|_| XtaskError::MissingEnv(PG_ADMIN_VAR))?;
    Ok(DbTarget {
        admin_url: Url::parse(&raw)?,
        name: owned_db_name(&workspace_tag(root)?, kind),
    })
}

/// Rebuilds the dev database from `scripts/schema.sql`, then regenerates (or with `check`
/// verifies) the offline `.sqlx` metadata of every query in the workspace against it.
pub fn sqlx_prepare(root: &Path, check: bool) -> Result<(), XtaskError> {
    let dev = target_from_env(root, &DbKind::Dev)?;
    reset(root, &dev)?;
    let mut cmd = Command::new("cargo");
    cmd.current_dir(root)
        .args(["sqlx", "prepare", "--workspace"]);
    if check {
        cmd.arg("--check");
    }
    cmd.args([
        "--",
        "--all-targets",
        "--profile",
        "release-fast",
        "--keep-going",
    ])
    .env("DATABASE_URL", dev.url().as_str())
    .env("SQLX_OFFLINE", "false");
    run(cmd, "cargo sqlx prepare")
}
