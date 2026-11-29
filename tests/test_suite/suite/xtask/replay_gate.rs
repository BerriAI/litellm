use std::path::PathBuf;

use ::xtask::replay_gate::manifest::{ReconciliationStatus, load};
use ::xtask::replay_gate::o2::{O2Outcome, cost_within, estimated_usage_within, usage_within};
use litellm_test_suite::dist_dir;

const MANIFEST: &str = "batch_id = \"b1\"\nprovider = \"openai\"\nsamples = [\"s1\", \"s2\"]\nwindow_start = \"2026-11-01T10:00:00Z\"\nwindow_end = \"2026-11-01T11:00:00Z\"\ngateway_tip_sha = \"abc123\"\nprice_version = \"pv-1\"\ncredential_label = \"bench-credential\"\nrecorder = \"alice\"\nreviewer = \"bob\"\n\n[reconciliation]\nstatus = \"reconciled\"\nprovider_usage_total = 1000.0\nusage_granularity = 0.0\nusage_rows = 4\n";

fn place(case: &str, body: &str) -> PathBuf {
    let dir = dist_dir(case)
        .unwrap()
        .join("tests/test_suite/fixtures/replay/openai/batches/b1");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("manifest.toml");
    std::fs::write(&path, body).unwrap();
    path
}

#[test]
fn manifest_loads_the_adr_036_location_and_rejects_unknown_fields() {
    let path = place("replay_gate_manifest_ok", MANIFEST);
    assert!(path.ends_with("openai/batches/b1/manifest.toml"));
    let manifest = load(&path).unwrap();
    assert_eq!(manifest.batch_id, "b1");
    assert_eq!(manifest.discount_factor, 1.0);
    assert_eq!(manifest.samples, ["s1", "s2"]);
    assert_eq!(
        manifest.reconciliation.unwrap().status,
        ReconciliationStatus::Reconciled
    );
    assert!(manifest.window_end > manifest.window_start);
    let unknown = place(
        "replay_gate_manifest_unknown",
        &format!("{MANIFEST}surprise = 1\n"),
    );
    assert!(load(&unknown).is_err());
}

#[test]
fn manifest_skeleton_with_empty_windows_is_not_a_ready_batch() {
    let skeleton = MANIFEST
        .replace("2026-11-01T10:00:00Z", "")
        .replace("2026-11-01T11:00:00Z", "");
    assert!(load(&place("replay_gate_manifest_skeleton", &skeleton)).is_err());
}

#[test]
fn manifest_refuses_a_non_positive_discount_factor() {
    let body = format!("discount_factor = 0.0\n{MANIFEST}");
    assert!(load(&place("replay_gate_manifest_discount", &body)).is_err());
}

#[test]
fn usage_tolerance_is_zero_for_whole_token_exports() {
    assert!(usage_within(1000.0, 1000.0, 0.0, 12));
    assert!(!usage_within(1001.0, 1000.0, 0.0, 12));
    assert!(usage_within(1003.0, 1000.0, 0.5, 6));
    assert!(!usage_within(1004.0, 1000.0, 0.5, 6));
}

#[test]
fn estimated_usage_tolerance_is_five_percent() {
    assert!(estimated_usage_within(1049.0, 1000.0));
    assert!(!estimated_usage_within(1051.0, 1000.0));
    assert!(estimated_usage_within(951.0, 1000.0));
    assert!(!estimated_usage_within(949.0, 1000.0));
}

#[test]
fn cost_below_five_usd_is_not_reconcilable() {
    assert_eq!(
        cost_within(1.0, 4.0, 4.99, 10, 0.01, 0.0),
        O2Outcome::NotReconcilable
    );
    assert_eq!(
        cost_within(1.0, 10.0, 10.0, 10, 0.01, 0.0),
        O2Outcome::Within
    );
}

#[test]
fn cost_tolerance_combines_the_quantum_the_relative_band_and_estimated_samples() {
    assert_eq!(
        cost_within(1.0, 100.05, 100.0, 10, 0.01, 0.0),
        O2Outcome::Within
    );
    assert_eq!(
        cost_within(1.0, 100.2, 100.0, 10, 0.01, 0.0),
        O2Outcome::Outside
    );
    assert_eq!(
        cost_within(1.0, 100.2, 100.0, 10, 0.01, 4.0),
        O2Outcome::Within
    );
}

#[test]
fn discount_factor_scales_the_gateway_sum() {
    assert_eq!(
        cost_within(0.8, 125.0, 100.0, 10, 0.01, 0.0),
        O2Outcome::Within
    );
    assert_eq!(
        cost_within(1.0, 125.0, 100.0, 10, 0.01, 0.0),
        O2Outcome::Outside
    );
}
