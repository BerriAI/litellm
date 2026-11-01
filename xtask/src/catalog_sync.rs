//! `xtask catalog-sync`: refreshes the vendored price catalog from a remote source under the
//! same parse and integrity policy the runtime refresh job applies (design §8.8).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use ipnet::IpNet;
use litellm_domain::cost::catalog::{
    CatalogDocument, CatalogError, IntegrityError, IntegrityLimits, MAX_CATALOG_BYTES,
    check_integrity, parse_document,
};
use litellm_infra_catalog::remote::{RefreshSourceConfig, RemoteCatalogSource, RetryPolicy};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_ports::catalog::{CatalogSource, CatalogSourceError};
use ulid::Ulid;
use url::Url;

use crate::XtaskError;

/// Why a catalog could not be taken over.
#[derive(Debug, thiserror::Error)]
pub enum CatalogSyncError {
    /// The source rejected its configuration or the fetch failed.
    #[error(transparent)]
    Source(#[from] CatalogSourceError),
    /// The HTTP client could not be built.
    #[error("http client error: {0}")]
    Http(String),
    /// A catalog (fetched or current) is not a valid document.
    #[error(transparent)]
    Parse(#[from] CatalogError),
    /// The fetched catalog is too small or shrank too much against the current one.
    #[error(transparent)]
    Integrity(#[from] IntegrityError),
}

/// Inputs of one sync.
#[derive(Debug, Clone)]
pub struct SyncOptions {
    pub url: Url,
    /// Hex sha256 the fetched bytes must have.
    pub expected_sha256: Option<String>,
    /// Internal networks the source may be fetched from (empty: public addresses only).
    pub allow_private: Vec<IpNet>,
    /// The file to refresh.
    pub target: PathBuf,
    /// Report the difference without writing.
    pub check_only: bool,
}

/// Result of one sync.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncOutcome {
    /// The fetched catalog is byte-identical to the target.
    Unchanged,
    /// `check_only`: the target differs from the fetched catalog and was not written.
    WouldUpdate {
        old_sha256: String,
        new_sha256: String,
        loaded: usize,
        failed: usize,
    },
    /// The target was replaced atomically.
    Updated {
        old_sha256: String,
        new_sha256: String,
        loaded: usize,
        failed: usize,
    },
}

/// Fetches the catalog, applies the runtime integrity policy against the current target and
/// replaces the target atomically. Nothing is written unless every check passed.
pub fn run(opts: &SyncOptions) -> Result<SyncOutcome, XtaskError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(sync(opts))
}

async fn sync(opts: &SyncOptions) -> Result<SyncOutcome, XtaskError> {
    let current = parse_document(&fs::read(&opts.target)?).map_err(CatalogSyncError::from)?;
    let http = HttpClients::new(HttpConfig::default())
        .map_err(|e| CatalogSyncError::Http(e.to_string()))?;
    let source = RemoteCatalogSource::new(
        &http,
        RefreshSourceConfig {
            url: opts.url.clone(),
            expected_sha256: opts.expected_sha256.clone(),
            pinned_commit: None,
            allow_private: opts.allow_private.clone(),
            max_bytes: MAX_CATALOG_BYTES,
            retry: RetryPolicy::default(),
        },
    )
    .map_err(CatalogSyncError::from)?;
    let fetched = source.fetch().await.map_err(CatalogSyncError::from)?;
    let fetched_doc = parse_document(&fetched.bytes).map_err(CatalogSyncError::from)?;
    check_integrity(
        &fetched_doc,
        Some(current.loaded()),
        &IntegrityLimits::default(),
    )
    .map_err(CatalogSyncError::from)?;
    print_report(&fetched_doc);
    if fetched_doc.content_sha256 == current.content_sha256 {
        return Ok(SyncOutcome::Unchanged);
    }
    let old_sha256 = current.content_sha256;
    let new_sha256 = fetched_doc.content_sha256.clone();
    let loaded = fetched_doc.loaded();
    let failed = fetched_doc.report.failed.len();
    if opts.check_only {
        return Ok(SyncOutcome::WouldUpdate {
            old_sha256,
            new_sha256,
            loaded,
            failed,
        });
    }
    write_atomic(&opts.target, &fetched.bytes)?;
    Ok(SyncOutcome::Updated {
        old_sha256,
        new_sha256,
        loaded,
        failed,
    })
}

fn print_report(doc: &CatalogDocument) {
    println!(
        "catalog: {} entries, {} loaded, {} failed",
        doc.report.entries_total,
        doc.loaded(),
        doc.report.failed.len()
    );
    for (model, reason) in &doc.report.failed {
        println!("  failed: {model}: {reason}");
    }
}

/// Writes `bytes` to a temporary file next to `target` and renames it over `target`, then (on
/// unix) fsyncs the parent directory so the rename survives a crash. On any failure before the
/// rename the temporary file is removed and `target` is left as it was; a directory fsync
/// failure is returned after the rename, when `target` already holds the new content.
pub fn write_atomic(target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let name = target.file_name().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "target has no file name")
    })?;
    let mut temp_name = std::ffi::OsString::from(".");
    temp_name.push(name);
    temp_name.push(format!(".{}.tmp", Ulid::new()));
    let temp = target.with_file_name(temp_name);
    let mut file = File::create_new(&temp)?;
    let result = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&temp, target));
    if let Err(error) = result {
        if let Err(cleanup) = fs::remove_file(&temp) {
            eprintln!(
                "xtask catalog-sync: cannot remove temporary file {}: {cleanup}",
                temp.display()
            );
        }
        return Err(error);
    }
    sync_parent_dir(target)
}

#[cfg(unix)]
fn sync_parent_dir(target: &Path) -> std::io::Result<()> {
    let dir = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    File::open(dir)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent_dir(_target: &Path) -> std::io::Result<()> {
    Ok(())
}
