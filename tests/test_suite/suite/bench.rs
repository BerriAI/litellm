//! The G3 hot-account driver `bench_hot_account` (adr_007 §5, §6 G3; plan D2, D3). Only the
//! non-live smoke runs here: a short low-rate run on a test database, reported as
//! `environment = "non_conforming"` (never a verdict).

use std::time::Duration;

use litellm_test_suite::dist_dir;
use litellm_test_suite::pg::TestDb;
use toml::{Table, Value};

/// The adr_007 §3 envelope (p50 and p99, milliseconds) as a calibration file.
const ENVELOPE: &str = "\
[R]
p50_ms = 0.25
p99_ms = 0.80

[r]
p50_ms = 0.30
p99_ms = 1.00

[p]
p50_ms = 0.40
p99_ms = 1.20

[C]
p50_ms = 1.50
p99_ms = 4.00
";

/// Longest the smoke may take, database rebuild and seeding included.
const SMOKE_LIMIT: Duration = Duration::from_secs(180);

fn at<'a>(table: &'a Table, path: &[&str]) -> &'a Value {
    let (last, parents) = path.split_last().unwrap();
    let mut t = table;
    for key in parents {
        t = t[*key]
            .as_table()
            .unwrap_or_else(|| panic!("`{key}` is not a table"));
    }
    &t[*last]
}

fn int(table: &Table, path: &[&str]) -> i64 {
    at(table, path)
        .as_integer()
        .unwrap_or_else(|| panic!("{path:?} is not an integer"))
}

fn float(table: &Table, path: &[&str]) -> f64 {
    at(table, path)
        .as_float()
        .unwrap_or_else(|| panic!("{path:?} is not a float"))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn hot_account_driver_smoke() {
    let db = TestDb::fresh("bench_hot_account_smoke").unwrap();
    let dir = dist_dir("bench_hot_account_smoke").unwrap();
    let calibration = dir.join("calibration.toml");
    std::fs::write(&calibration, ENVELOPE).unwrap();
    let out = dir.join("report");
    let mut driver = tokio::process::Command::new(env!("CARGO_BIN_EXE_bench_hot_account"));
    driver
        .arg("--pg-url")
        .arg(db.url())
        .arg("--direct-url")
        .arg(db.url())
        .arg("--calibration")
        .arg(&calibration)
        .args(["--instances", "2", "--pool-admission", "2"])
        .args(["--background-rate", "10"])
        .arg("--out")
        .arg(&out)
        .arg("--smoke")
        .kill_on_drop(true);
    let status = tokio::time::timeout(SMOKE_LIMIT, driver.status())
        .await
        .expect("the smoke timed out")
        .unwrap();
    assert!(status.success(), "bench_hot_account exited with {status}");

    let report: Table = std::fs::read_to_string(out.join("report.toml"))
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(report["environment"].as_str(), Some("non_conforming"));
    assert_eq!(report["mode"].as_str(), Some("smoke"));
    assert!(!report["git_sha"].as_str().unwrap().is_empty());
    // Θ_max = 1/((2·0.4 + 1.5) + (3·0.4 + 1.5)) ms = 1/5.0 ms.
    assert!((float(&report, &["theta_max_rps"]) - 200.0).abs() < 1e-6);
    assert_eq!(int(&report, &["max_statements", "admit"]), 5);
    assert_eq!(int(&report, &["max_statements_after_lock", "admit"]), 1);
    assert_eq!(int(&report, &["max_statements", "dispatch"]), 2);
    assert_eq!(int(&report, &["max_statements", "settle"]), 5);
    assert_eq!(int(&report, &["max_statements_after_lock", "settle"]), 2);
    assert!(int(&report, &["completed"]) > 0);
    assert_eq!(int(&report, &["errors"]), 0);
    assert_eq!(int(&report, &["dropped"]), 0);

    let run = report["runs"].as_array().unwrap()[0].as_table().unwrap();
    let window = run["phases"].as_array().unwrap()[0].as_table().unwrap();
    assert_eq!(window["label"].as_str(), Some("window"));
    assert!(int(window, &["completed_hot"]) > 0);
    assert!(float(window, &["latency_ms", "hot", "p50"]) > 0.0);
    assert!(float(window, &["lock_held_ms", "admit_hot", "p50"]) > 0.0);
    assert!(float(window, &["lock_held_ms", "settle_hot", "p50"]) > 0.0);
    assert!(int(window, &["lock_waits", "samples"]) > 0);
    // The rollup rows are observed separately from the account rows (both are present even
    // when no waiter was seen).
    int(window, &["lock_waits", "rollup_waiters"]);
    int(window, &["lock_waits", "account_waiters"]);
    drop(db);
}
