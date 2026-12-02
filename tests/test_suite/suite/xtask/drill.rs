use std::path::PathBuf;
use std::time::Duration;

use ::xtask::XtaskError;
use ::xtask::drill::{Outage, TimelineRow, check_target, parse_timeline, rto_from_timeline};
use litellm_test_suite::dist_dir;
use url::Url;

const DRILL_DB: &str = "litellm_drill_pg_failover";

fn url(name: &str) -> Url {
    Url::parse(&format!(
        "postgres://drill_user:s3cret-pw@127.0.0.1:5432/{name}"
    ))
    .unwrap()
}

fn attest(case: &str, body: &str) -> PathBuf {
    let path = dist_dir(case).unwrap().join("attestation.toml");
    std::fs::write(&path, body).unwrap();
    path
}

fn attestation_for(database: &str) -> String {
    format!(
        "database = \"{database}\"\ndisposable = true\nattested_by = \"drill-owner\"\nattested_at = \"2026-12-02\"\n"
    )
}

#[test]
fn drill_refuses_every_target_outside_its_policy() {
    let good = attest("drill_policy_good", &attestation_for(DRILL_DB));
    let tag_db = "litellm_rust_0123abcd_dev";
    let long_db = format!("litellm_drill_{}", "a".repeat(41));
    let refused = [
        ("litellm_rust_test", "litellm_rust_test"),
        (tag_db, tag_db),
        ("litellm_bench_x", "litellm_bench_x"),
        ("trading_system", "trading_system"),
        ("litellm", "litellm"),
        ("litellm_drill_", "litellm_drill_"),
        ("litellm_drill_Upper", "litellm_drill_Upper"),
        ("litellm_drill_a-b", "litellm_drill_a-b"),
        (long_db.as_str(), long_db.as_str()),
        ("", ""),
    ];
    for (name, confirm) in refused {
        let target = url(name);
        let error = check_target(&target, &good, confirm).unwrap_err();
        assert!(
            !error.to_string().contains("s3cret-pw"),
            "{name}: the error repeats the password: {error}"
        );
    }
    let foreign = check_target(&url("litellm_rust_test"), &good, "litellm_rust_test").unwrap_err();
    assert!(
        matches!(foreign, XtaskError::ForeignDatabase(_)),
        "{foreign}"
    );
}

#[test]
fn drill_refuses_a_missing_wrong_or_unconfirmed_attestation() {
    let target = url(DRILL_DB);
    let missing = dist_dir("drill_policy_missing")
        .unwrap()
        .join("absent.toml");
    assert!(check_target(&target, &missing, DRILL_DB).is_err());

    let good = attest("drill_policy_confirm", &attestation_for(DRILL_DB));
    assert!(
        check_target(&target, &good, "litellm_drill_other").is_err(),
        "a confirmation that is not the database name"
    );
    assert!(check_target(&target, &good, "").is_err());

    let other_db = attest(
        "drill_policy_other_db",
        &attestation_for("litellm_drill_redis"),
    );
    assert!(check_target(&target, &other_db, DRILL_DB).is_err());

    let not_disposable = attest(
        "drill_policy_not_disposable",
        &attestation_for(DRILL_DB).replace("disposable = true", "disposable = false"),
    );
    assert!(check_target(&target, &not_disposable, DRILL_DB).is_err());

    let nobody = attest(
        "drill_policy_nobody",
        &attestation_for(DRILL_DB).replace("drill-owner", " "),
    );
    assert!(check_target(&target, &nobody, DRILL_DB).is_err());

    let unknown_key = attest(
        "drill_policy_unknown_key",
        &format!("{}surprise = 1\n", attestation_for(DRILL_DB)),
    );
    assert!(check_target(&target, &unknown_key, DRILL_DB).is_err());

    let garbage = attest("drill_policy_garbage", "not toml = = =");
    assert!(check_target(&target, &garbage, DRILL_DB).is_err());
}

#[test]
fn drill_accepts_a_confirmed_attested_drill_database() {
    let good = attest("drill_policy_accept", &attestation_for(DRILL_DB));
    assert_eq!(
        check_target(&url(DRILL_DB), &good, DRILL_DB).unwrap(),
        DRILL_DB
    );
}

fn row(at_ms: u64, ready: u16, canary: u16) -> TimelineRow {
    TimelineRow {
        at_ms,
        ready,
        canary,
    }
}

#[test]
fn rto_is_measured_from_first_failure_to_stable_recovery() {
    let rows = [
        row(0, 200, 200),
        row(100, 200, 200),
        row(200, 503, 503),
        row(300, 0, 0),
        row(400, 200, 503),
        row(500, 200, 200),
        row(600, 200, 200),
        row(700, 200, 200),
        row(800, 200, 200),
    ];
    assert_eq!(
        rto_from_timeline(&rows, 3),
        Outage::Recovered(Duration::from_millis(500)),
        "from the failure at 200 ms to the third healthy row at 700 ms"
    );
}

#[test]
fn rto_restarts_the_stable_run_after_a_flap() {
    let rows = [
        row(0, 503, 503),
        row(100, 200, 200),
        row(200, 200, 200),
        row(300, 503, 200),
        row(400, 200, 200),
        row(500, 200, 200),
        row(600, 200, 200),
    ];
    assert_eq!(
        rto_from_timeline(&rows, 3),
        Outage::Recovered(Duration::from_millis(600))
    );
}

#[test]
fn rto_counts_a_failed_canary_with_a_ready_gateway_as_down() {
    let rows = [
        row(0, 200, 200),
        row(100, 200, 503),
        row(200, 200, 200),
        row(300, 200, 200),
    ];
    assert_eq!(
        rto_from_timeline(&rows, 2),
        Outage::Recovered(Duration::from_millis(200))
    );
}

#[test]
fn rto_is_none_when_the_gateway_never_failed() {
    let rows = [row(0, 200, 200), row(100, 200, 204), row(200, 200, 200)];
    assert_eq!(rto_from_timeline(&rows, 2), Outage::None);
    assert_eq!(rto_from_timeline(&[], 2), Outage::None);
}

#[test]
fn a_timeline_that_never_recovers_is_not_a_pass() {
    let rows = [row(0, 200, 200), row(100, 503, 503), row(200, 200, 200)];
    assert_eq!(
        rto_from_timeline(&rows, 3),
        Outage::NotRecovered { since_ms: 100 }
    );
}

#[test]
fn timeline_lines_round_trip_and_malformed_input_is_refused() {
    let rows = [row(0, 200, 200), row(100, 0, 0)];
    let text: String = rows.iter().map(|r| format!("{}\n", r.to_line())).collect();
    assert_eq!(parse_timeline(&text).unwrap(), rows);
    assert!(parse_timeline("0\t200\n").is_err(), "a missing field");
    assert!(
        parse_timeline("0\t200\t200\t1\n").is_err(),
        "an extra field"
    );
    assert!(parse_timeline("x\t200\t200\n").is_err());
    assert!(
        parse_timeline("100\t200\t200\n0\t200\t200\n").is_err(),
        "rows out of time order"
    );
}
