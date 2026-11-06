//! The G6 outbox sequencer driver `bench_sequencer` (adr_007 G6, plan D31): target database
//! policy, argument parsing, the stable report format and a small prefill-and-drain run.

use std::time::Duration;

use litellm_test_suite::pg::TestDb;
use litellm_test_suite::sequencer_bench::run;
use xtask::bench_outbox::{TargetPolicy, check_target};
use xtask::bench_sequencer::{BatchSample, SequencerArgs, SequencerReport};

fn url_of(name: &str) -> url::Url {
    url::Url::parse(&format!("postgres://user:pw@localhost:5432/{name}")).unwrap()
}

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn driver_refuses_a_non_bench_database() {
    for name in [
        "litellm_rust_test",
        "litellm_rust_0123abcd_dev",
        "postgres",
        "litellm_bench_",
        "litellm_bench_UPPER",
        "other_litellm_bench_x",
    ] {
        assert!(
            check_target(&url_of(name), TargetPolicy::BenchDatabase).is_err(),
            "{name}"
        );
    }
    assert_eq!(
        check_target(
            &url_of("litellm_bench_g6_run1"),
            TargetPolicy::BenchDatabase
        )
        .unwrap(),
        "litellm_bench_g6_run1"
    );
}

#[tokio::test]
async fn bench_sequencer_binary_exits_2_on_bad_flags_and_1_on_a_foreign_database() {
    let bad = tokio::process::Command::new(env!("CARGO_BIN_EXE_bench_sequencer"))
        .args(["--prefill", "10"])
        .output()
        .await
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    let foreign = tokio::process::Command::new(env!("CARGO_BIN_EXE_bench_sequencer"))
        .args([
            "--db-url",
            "postgres://user:s3cret@localhost:5432/postgres",
            "--prefill",
            "10",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(foreign.status.code(), Some(1));
    let shown = String::from_utf8_lossy(&foreign.stderr).into_owned()
        + &String::from_utf8_lossy(&foreign.stdout);
    assert!(!shown.contains("s3cret"), "{shown}");
}

#[test]
fn args_require_both_flags_and_a_bounded_row_count() {
    let ok = SequencerArgs::parse(&args(&[
        "--db-url",
        "postgres://h/litellm_bench_x",
        "--prefill",
        "1000000",
    ]))
    .unwrap();
    assert_eq!(ok.prefill, 1_000_000);
    for bad in [
        args(&["--db-url", "postgres://h/litellm_bench_x"]),
        args(&["--prefill", "5"]),
        args(&["--db-url", "postgres://h/litellm_bench_x", "--prefill", "0"]),
        args(&[
            "--db-url",
            "postgres://h/litellm_bench_x",
            "--prefill",
            "many",
        ]),
        args(&[
            "--db-url",
            "postgres://h/a",
            "--db-url",
            "postgres://h/b",
            "--prefill",
            "5",
        ]),
        args(&[
            "--db-url",
            "postgres://h/litellm_bench_x",
            "--prefill",
            "5",
            "--rate",
            "1",
        ]),
    ] {
        assert!(SequencerArgs::parse(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn report_format_is_stable() {
    let report = SequencerReport {
        database: "litellm_bench_x".to_owned(),
        prefill: 7000,
        samples: vec![
            BatchSample {
                rows: 5000,
                deduplicated: 0,
                high: 5000,
                elapsed_ms: 40,
            },
            BatchSample {
                rows: 2000,
                deduplicated: 10,
                high: 6990,
                elapsed_ms: 20,
            },
        ],
        elapsed: Duration::from_millis(100),
    };
    assert_eq!(
        report.render(),
        "batch index=1 rows=5000 deduplicated=0 high=5000 elapsed_ms=40\n\
         batch index=2 rows=2000 deduplicated=10 high=6990 elapsed_ms=20\n\
         summary database=litellm_bench_x prefill=7000 batches=2 rows=7000 elapsed_ms=100 events_per_s=70000\n"
    );
}

#[tokio::test]
async fn prefill_then_drain_reports_one_span_sample_per_batch() {
    let db = TestDb::fresh("bench_g6_drain").unwrap();
    let url = url::Url::parse(&db.url()).unwrap();
    let report = run(
        &SequencerArgs {
            db_url: url,
            prefill: 10_000,
        },
        TargetPolicy::OwnedTestCase,
    )
    .await
    .unwrap();
    assert_eq!(report.database, db.name());
    assert_eq!(
        report.samples.len(),
        2,
        "10 000 rows are two 5 000-row batches"
    );
    assert_eq!(report.rows(), 10_000);
    assert_eq!(report.samples.last().map(|s| s.high), Some(10_000));

    let pool = db.pool().await.unwrap();
    let left = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    let logged = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_log"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!((left, logged), (0, 10_000));
    pool.close().await;
}
