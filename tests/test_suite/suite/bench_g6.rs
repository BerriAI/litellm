//! The G6 outbox sequencer driver `bench_sequencer` (adr_007 G6, plan D31): target database
//! policy, argument parsing, the stable report format and a small prefill-and-drain run.

use std::time::Duration;

use litellm_app::SystemClock;
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::integration::EventLogRepo;
use litellm_test_suite::outbox_injector::{InjectedEvent, insert_batch};
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::pg::test_pool_sizes;
use litellm_test_suite::sequencer_bench::run;
use litellm_test_suite::sequencer_bench::{elect, lags_from_log, watermark};
use litellm_util::secret::SecretValue;
use xtask::bench_outbox::{TargetPolicy, check_target};
use xtask::bench_sequencer::{
    BatchSample, Injection, Lag, SequencerArgs, SequencerReport, lag_quantiles,
};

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
        lag: None,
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
            injection: None,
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

#[test]
fn injection_flags_go_together_and_prefill_zero_needs_them() {
    let base = ["--db-url", "postgres://h/litellm_bench_x"];
    let parse = |extra: &[&str]| {
        let mut flags = args(&base);
        flags.extend(args(extra));
        SequencerArgs::parse(&flags)
    };
    let mixed = parse(&[
        "--prefill",
        "0",
        "--inject-rate",
        "5000",
        "--inject-duration",
        "600s",
    ])
    .unwrap();
    assert_eq!(
        mixed.injection,
        Some(Injection::new(5000, Duration::from_secs(600)))
    );
    assert_eq!(mixed.prefill, 0);
    assert!(parse(&["--prefill", "5"]).unwrap().injection.is_none());
    for bad in [
        &["--prefill", "0"][..],
        &["--prefill", "5", "--inject-rate", "100"],
        &["--prefill", "5", "--inject-duration", "10s"],
        &[
            "--prefill",
            "5",
            "--inject-rate",
            "0",
            "--inject-duration",
            "10s",
        ],
        &[
            "--prefill",
            "5",
            "--inject-rate",
            "100",
            "--inject-duration",
            "0s",
        ],
        &[
            "--prefill",
            "5",
            "--inject-rate",
            "fast",
            "--inject-duration",
            "10s",
        ],
        &[
            "--prefill",
            "5",
            "--inject-rate",
            "1",
            "--inject-rate",
            "2",
            "--inject-duration",
            "10s",
        ],
    ] {
        assert!(parse(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn lag_quantiles_are_nearest_rank_over_the_raw_values() {
    let mut micros: Vec<u64> = (1..=100).map(|ms| ms * 1000).rev().collect();
    let lag = lag_quantiles(&mut micros).unwrap();
    assert_eq!(lag.events, 100);
    assert!((lag.p50_ms - 50.0).abs() < 1e-9, "{lag:?}");
    assert!((lag.p99_ms - 99.0).abs() < 1e-9, "{lag:?}");
    let mut one = vec![2500];
    let single = lag_quantiles(&mut one).unwrap();
    assert_eq!((single.p50_ms, single.p99_ms), (2.5, 2.5));
    assert!(
        lag_quantiles(&mut []).is_err(),
        "no events is an error, not zero lag"
    );
}

#[test]
fn report_adds_a_lag_line_only_in_the_mixed_mode() {
    let report = SequencerReport {
        database: "litellm_bench_x".to_owned(),
        prefill: 0,
        samples: vec![BatchSample {
            rows: 100,
            deduplicated: 0,
            high: 100,
            elapsed_ms: 5,
        }],
        elapsed: Duration::from_millis(100),
        lag: Some(Lag {
            events: 100,
            p50_ms: 12.5,
            p99_ms: 40.0,
        }),
    };
    let text = report.render();
    assert!(
        text.ends_with("lag events=100 p50_ms=12.500 p99_ms=40.000\n"),
        "{text}"
    );
    assert!(text.contains("summary database=litellm_bench_x prefill=0 batches=1 rows=100"));
}

#[tokio::test(flavor = "current_thread")]
async fn mixed_mode_sequences_every_injected_event_and_reports_its_lag() {
    let db = TestDb::fresh("bench_g6_mixed").unwrap();
    let url = url::Url::parse(&db.url()).unwrap();
    let report = run(
        &SequencerArgs {
            db_url: url,
            prefill: 0,
            injection: Some(Injection::new(2000, Duration::from_secs(2))),
        },
        TargetPolicy::OwnedTestCase,
    )
    .await
    .unwrap();
    let lag = report.lag.expect("the mixed mode reports a lag");
    assert_eq!(lag.events, 4000, "2000 events/s for 2 s");
    assert!(lag.p50_ms >= 0.0 && lag.p99_ms >= lag.p50_ms, "{lag:?}");
    assert_eq!(report.rows(), 4000);
    assert!(report.samples.iter().all(|s| s.rows > 0));
    assert!(report.render().contains("\nlag events=4000 "));

    let pool = db.pool().await.unwrap();
    let left = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    let logged = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_log"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!((left, logged), (0, 4000));
    pool.close().await;
}

#[tokio::test(flavor = "current_thread")]
async fn mixed_mode_with_a_prefill_measures_only_the_injected_events() {
    let db = TestDb::fresh("bench_g6_mixed_prefill").unwrap();
    let url = url::Url::parse(&db.url()).unwrap();
    let report = run(
        &SequencerArgs {
            db_url: url,
            prefill: 3000,
            injection: Some(Injection::new(1000, Duration::from_secs(1))),
        },
        TargetPolicy::OwnedTestCase,
    )
    .await
    .unwrap();
    assert_eq!(
        report.rows(),
        4000,
        "prefill and injected rows are all sequenced"
    );
    assert_eq!(report.lag.map(|lag| lag.events), Some(1000));
}

#[test]
fn the_memory_ceiling_refuses_an_injection_that_would_not_fit() {
    let mut window = Injection::new(5000, Duration::from_secs(600));
    assert_eq!(window.events().unwrap(), 3_000_000);
    window.check_memory().unwrap();
    window.memory_ceiling_mib = 100;
    let err = window.check_memory().unwrap_err().to_string();
    assert!(
        err.contains("3000000 events") && err.contains("100 MiB"),
        "{err}"
    );
    let flags = args(&[
        "--db-url",
        "postgres://h/litellm_bench_x",
        "--prefill",
        "0",
        "--inject-rate",
        "5000",
        "--inject-duration",
        "600s",
        "--memory-ceiling-mib",
        "100",
    ]);
    assert!(
        SequencerArgs::parse(&flags).is_err(),
        "parse refuses it before anything runs"
    );
    let tuned = SequencerArgs::parse(&args(&[
        "--db-url",
        "postgres://h/litellm_bench_x",
        "--prefill",
        "0",
        "--inject-rate",
        "10",
        "--inject-duration",
        "10s",
        "--readback-batch",
        "7",
        "--memory-ceiling-mib",
        "1",
    ]))
    .unwrap();
    let injection = tuned.injection.unwrap();
    assert_eq!(
        (injection.readback_batch, injection.memory_ceiling_mib),
        (7, 1)
    );
    for bad in [
        &["--readback-batch", "0"][..],
        &["--readback-batch", "1000001"],
        &["--memory-ceiling-mib", "0"],
    ] {
        let mut flags = args(&[
            "--db-url",
            "postgres://h/litellm_bench_x",
            "--prefill",
            "0",
            "--inject-rate",
            "10",
            "--inject-duration",
            "10s",
        ]);
        flags.extend(args(bad));
        assert!(SequencerArgs::parse(&flags).is_err(), "{bad:?}");
    }
    let orphan = SequencerArgs::parse(&args(&[
        "--db-url",
        "postgres://h/litellm_bench_x",
        "--prefill",
        "5",
        "--readback-batch",
        "7",
    ]));
    assert!(
        orphan.is_err(),
        "read-back tuning without an injection is refused"
    );
}

/// Injects `rows` events, sequences them all, and returns the events with the
/// watermark from before.
async fn injected_and_sequenced(pools: &PgPools, rows: u64) -> (i64, Vec<InjectedEvent>) {
    let pool = pools.jobs();
    let org = sqlx::types::Uuid::from(ulid::Ulid::new());
    let team = sqlx::types::Uuid::from(ulid::Ulid::new());
    let before = watermark(pool).await.unwrap();
    let mut events = Vec::new();
    let mut left = rows;
    while left > 0 {
        let size = left.min(300);
        events.extend(insert_batch(pool, size, org, team).await.unwrap());
        left -= size;
    }
    let lease = elect(pool).await.unwrap();
    let log = PgEventLog::new(pools, std::sync::Arc::new(SystemClock));
    while log.sequence_batch(&lease, 200).await.unwrap().moved > 0 {}
    (before, events)
}

#[tokio::test]
async fn a_tiny_readback_batch_gives_the_same_lags_as_one_unbatched_read() {
    let db = TestDb::fresh("bench_g6_readback").unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(60),
        admission_statement_timeout: Duration::from_secs(60),
        application_name: "litellm-test-readback".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let (before, events) = injected_and_sequenced(&pools, 650).await;
    let pool = pools.jobs();
    let unbatched = lags_from_log(pool, before, events.clone(), 1_000_000)
        .await
        .unwrap();
    assert_eq!(unbatched.len(), 650);
    for batch in [1u32, 7, 649, 650] {
        let batched = lags_from_log(pool, before, events.clone(), batch)
            .await
            .unwrap();
        assert_eq!(batched, unbatched, "batch {batch}");
    }
    let (mut a, mut b) = (unbatched.clone(), unbatched);
    b.reverse();
    assert_eq!(
        lag_quantiles(&mut a).unwrap(),
        lag_quantiles(&mut b).unwrap()
    );

    let mut with_ghost = events;
    with_ghost.push(InjectedEvent {
        event_id: sqlx::types::Uuid::from(ulid::Ulid::new()),
        inserted_us: 0,
    });
    let err = lags_from_log(pool, before, with_ghost, 7)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("1 of 651 injected events never reached event_log"),
        "{err}"
    );
    pools.close().await.unwrap();
}
