use std::path::{Path, PathBuf};

use ::xtask::XtaskError;
use ::xtask::catalog_sync::{CatalogSyncError, SyncOptions, SyncOutcome, run, write_atomic};
use litellm_domain::cost::catalog::{IntegrityError, content_sha256, parse_document};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_ports::catalog::CatalogSourceError;
use litellm_test_suite::catalog_fixture::{
    Server, catalog_truncated_to_40, catalog_with_changed_price,
};
use litellm_test_suite::dist_dir;

const TARGET_NAME: &str = "model_prices_and_context_window.json";

/// A copy of the embedded catalog under `dist/test_suite/<case>/`.
fn target_copy(case: &str) -> PathBuf {
    let target = dist_dir(case).unwrap().join(TARGET_NAME);
    std::fs::write(&target, EMBEDDED_PRICE_CATALOG).unwrap();
    target
}

fn options(server: &Server, target: &Path, check_only: bool) -> SyncOptions {
    SyncOptions {
        url: server.url(),
        expected_sha256: None,
        allow_private: vec!["127.0.0.0/8".parse().unwrap()],
        target: target.to_owned(),
        check_only,
    }
}

/// `run` owns a runtime, so it runs off the test's runtime.
async fn sync(opts: SyncOptions) -> Result<SyncOutcome, XtaskError> {
    tokio::task::spawn_blocking(move || run(&opts))
        .await
        .unwrap()
}

fn entries_in(dir: &Path) -> usize {
    std::fs::read_dir(dir).unwrap().count()
}

#[tokio::test(flavor = "multi_thread")]
async fn sync_updates_file_when_valid() {
    let target = target_copy("catalog_sync_updates");
    let served = catalog_with_changed_price().unwrap();
    let server = Server::start(&served, 0).await.unwrap();
    let outcome = sync(options(&server, &target, false)).await.unwrap();
    let new_doc = parse_document(&served).unwrap();
    assert_eq!(
        outcome,
        SyncOutcome::Updated {
            old_sha256: content_sha256(EMBEDDED_PRICE_CATALOG),
            new_sha256: content_sha256(&served),
            loaded: new_doc.loaded(),
            failed: new_doc.report.failed.len(),
        }
    );
    assert_eq!(std::fs::read(&target).unwrap(), served);
    assert_eq!(entries_in(target.parent().unwrap()), 1, "no temp file left");
}

#[tokio::test(flavor = "multi_thread")]
async fn sync_rejects_shrunk_catalog_and_leaves_file_untouched() {
    let target = target_copy("catalog_sync_shrunk");
    let server = Server::start(&catalog_truncated_to_40().unwrap(), 0)
        .await
        .unwrap();
    let error = sync(options(&server, &target, false)).await.unwrap_err();
    assert!(
        matches!(
            error,
            XtaskError::Catalog(CatalogSyncError::Integrity(IntegrityError::TooFewEntries {
                loaded: 40,
                ..
            }))
        ),
        "{error:?}"
    );
    assert_eq!(std::fs::read(&target).unwrap(), EMBEDDED_PRICE_CATALOG);
    assert_eq!(entries_in(target.parent().unwrap()), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn check_mode_reports_without_writing() {
    let target = target_copy("catalog_sync_check");
    let served = catalog_with_changed_price().unwrap();
    let server = Server::start(&served, 0).await.unwrap();
    let outcome = sync(options(&server, &target, true)).await.unwrap();
    assert!(matches!(
        outcome,
        SyncOutcome::WouldUpdate { ref old_sha256, ref new_sha256, .. }
            if *old_sha256 == content_sha256(EMBEDDED_PRICE_CATALOG)
                && *new_sha256 == content_sha256(&served)
    ));
    assert_eq!(std::fs::read(&target).unwrap(), EMBEDDED_PRICE_CATALOG);
    assert_eq!(entries_in(target.parent().unwrap()), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn unchanged_when_identical() {
    let target = target_copy("catalog_sync_unchanged");
    let server = Server::start(EMBEDDED_PRICE_CATALOG, 0).await.unwrap();
    for check_only in [false, true] {
        let outcome = sync(options(&server, &target, check_only)).await.unwrap();
        assert_eq!(outcome, SyncOutcome::Unchanged);
    }
    assert_eq!(std::fs::read(&target).unwrap(), EMBEDDED_PRICE_CATALOG);
}

#[tokio::test(flavor = "multi_thread")]
async fn sha256_pin_is_enforced_before_anything_is_written() {
    let target = target_copy("catalog_sync_pin");
    let served = catalog_with_changed_price().unwrap();
    let server = Server::start(&served, 0).await.unwrap();

    let mut wrong = options(&server, &target, false);
    wrong.expected_sha256 = Some(content_sha256(EMBEDDED_PRICE_CATALOG));
    let error = sync(wrong).await.unwrap_err();
    assert!(
        matches!(
            error,
            XtaskError::Catalog(CatalogSyncError::Source(
                CatalogSourceError::ChecksumMismatch { .. }
            ))
        ),
        "{error:?}"
    );
    assert_eq!(std::fs::read(&target).unwrap(), EMBEDDED_PRICE_CATALOG);

    let mut right = options(&server, &target, false);
    right.expected_sha256 = Some(content_sha256(&served));
    assert!(matches!(
        sync(right).await.unwrap(),
        SyncOutcome::Updated { .. }
    ));
    assert_eq!(std::fs::read(&target).unwrap(), served);
}

#[test]
fn write_atomic_replaces_content_and_leaves_no_temp_file() {
    let target = dist_dir("catalog_sync_atomic_ok")
        .unwrap()
        .join(TARGET_NAME);
    std::fs::write(&target, b"old").unwrap();
    write_atomic(&target, b"new").unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), b"new");
    assert_eq!(entries_in(target.parent().unwrap()), 1);
}

#[test]
fn write_atomic_failure_removes_temp_file_and_keeps_target() {
    // Renaming a file onto a non-empty directory fails after the temp file was written.
    let dir = dist_dir("catalog_sync_atomic_fail").unwrap();
    let target = dir.join(TARGET_NAME);
    std::fs::create_dir(&target).unwrap();
    std::fs::write(target.join("keep"), b"keep").unwrap();
    assert!(write_atomic(&target, b"new").is_err());
    assert_eq!(std::fs::read(target.join("keep")).unwrap(), b"keep");
    assert_eq!(entries_in(&dir), 1, "temp file must be removed");
}
