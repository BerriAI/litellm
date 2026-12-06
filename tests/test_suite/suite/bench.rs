//! The G3 hot-account driver `bench_hot_account` (adr_007 §5, §6 G3; plan D2, D3). Only the
//! non-live smoke runs here: a short low-rate run on a test database, reported as
//! `environment = "non_conforming"` (never a verdict).

use std::time::Duration;

use litellm_test_suite::dist_dir;
use litellm_test_suite::pg::TestDb;
use toml::{Table, Value};

/// The adr_007 §3 envelope (p50 and p99, milliseconds) as a calibration file.
pub(crate) const ENVELOPE: &str = "\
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

/// An attestation with every adr_007 §2 field present (the §2 values).
pub(crate) const ATTESTATION: &str = r#"
attested_by = "test-suite"
attested_at = "2026-11-01T00:00:00Z"
mock_upstream = { count = 1, vcpu = 8, memory_gib = 16, instance_type = "c-8" }
load_generator = { count = 1, vcpu = 16, memory_gib = 32, instance_type = "c-16" }

[network]
single_availability_zone = true
single_subnet = true
bandwidth_gbps = 10
arch = "x86_64"
os = "linux"

[gateway]
host = { count = 2, vcpu = 4, memory_gib = 8, instance_type = "c-4" }
tokio_worker_threads = 4
cargo_profile = "release-fast"

[pgbouncer]
host = { count = 1, vcpu = 2, memory_gib = 4, instance_type = "c-2" }
version = "1.23.1"
pool_mode = "transaction"
default_pool_size = 80
max_client_conn = 1000
max_prepared_statements = 200

[postgres]
primary = { count = 1, vcpu = 8, memory_gib = 64, instance_type = "m-8" }
standby = { count = 1, vcpu = 8, memory_gib = 64, instance_type = "m-8" }
version = "15.10"
pg_test_fsync_fdatasync_8k_avg_ms = 0.4
synchronous_commit = "on"
synchronous_standby_names = "FIRST 1 (standby1)"
fsync = "on"
full_page_writes = "on"
wal_sync_method = "fdatasync"
wal_level = "replica"
commit_delay = 0
wal_buffers = "64MB"
shared_buffers = "16GB"
max_wal_size = "16GB"
checkpoint_timeout = "15min"
checkpoint_completion_target = 0.9
wal_compression = "off"
max_connections = 200
autovacuum = "on"
standby_hot_standby = "on"

[redis]
host = { count = 6, vcpu = 2, memory_gib = 8, instance_type = "r-2" }
version = "7.2.5"
primaries = 3
replicas = 3
cluster_mode = true
appendonly = "no"
"#;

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
    let attestation = dir.join("attestation.toml");
    std::fs::write(&attestation, ATTESTATION).unwrap();
    let out = dir.join("report");
    let mut driver = tokio::process::Command::new(env!("CARGO_BIN_EXE_bench_hot_account"));
    driver
        .arg("--pg-url")
        .arg(db.url())
        .arg("--direct-url")
        .arg(db.url())
        .arg("--calibration")
        .arg(&calibration)
        .arg("--environment-attestation")
        .arg(&attestation)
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
    // A smoke is never conforming, attestation or not; the attestation is recorded.
    assert_eq!(report["environment"].as_str(), Some("non_conforming"));
    assert_eq!(
        at(
            &report,
            &["attestation", "postgres", "synchronous_standby_names"]
        )
        .as_str(),
        Some("FIRST 1 (standby1)")
    );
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

/// The committed record of the formal P2 G3 hot-account measurement (plan P2 Task 9 Step 6,
/// adr_007 §2 environment, register group G14).
const HOT_ACCOUNT_RECORD: &str = "docs/bench/2026-p2-g3-hot-account.md";

/// The live acceptance of the formal measurement: the record is committed and its run record
/// states the adr_007 environment (`environment` `conforming`, the only label that is a verdict).
/// Without the record the case is skipped (`local`) or fails (`release`); a record of a
/// non-conforming run fails in every mode.
#[test]
fn hot_account_measurement_is_recorded_on_a_conforming_environment() {
    let test = litellm_test_suite::test_id!();
    let path = litellm_test_suite::workspace_root().join(HOT_ACCOUNT_RECORD);
    let Ok(record) = std::fs::read_to_string(&path) else {
        let missing = format!("{HOT_ACCOUNT_RECORD} (the adr_007 §2 run of bench_hot_account)");
        let mode = litellm_test_suite::live::mode().unwrap();
        let log = litellm_test_suite::live::skip_log().unwrap();
        assert!(!litellm_test_suite::live::evaluate(mode, &test, &[&missing], log).unwrap());
        return;
    };
    let environment = record
        .lines()
        .map(|line| line.split('|').map(str::trim).collect::<Vec<_>>())
        .find(|cells| cells.get(1) == Some(&"`environment`"))
        .and_then(|cells| cells.get(2).map(|cell| cell.trim_matches('`').to_owned()));
    assert_eq!(
        environment.as_deref(),
        Some("conforming"),
        "{HOT_ACCOUNT_RECORD}: the run record names a conforming environment"
    );
}

/// An attestation missing a §2 field is rejected before any database work: a run is never
/// labelled from an incomplete statement of the environment.
#[tokio::test]
async fn incomplete_attestation_is_rejected() {
    let dir = dist_dir("bench_hot_account_attestation").unwrap();
    let calibration = dir.join("calibration.toml");
    std::fs::write(&calibration, ENVELOPE).unwrap();
    let attestation = dir.join("attestation.toml");
    let incomplete =
        ATTESTATION.replace("synchronous_standby_names = \"FIRST 1 (standby1)\"\n", "");
    assert_ne!(incomplete, ATTESTATION);
    std::fs::write(&attestation, incomplete).unwrap();
    let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_bench_hot_account"))
        .args(["--pg-url", "postgres://unused.invalid/none"])
        .args(["--direct-url", "postgres://unused.invalid/none"])
        .arg("--calibration")
        .arg(&calibration)
        .arg("--environment-attestation")
        .arg(&attestation)
        .args(["--hot-rate", "150", "--out"])
        .arg(dir.join("report"))
        .kill_on_drop(true)
        .output();
    let out = tokio::time::timeout(Duration::from_secs(30), out)
        .await
        .expect("the driver did not exit")
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("synchronous_standby_names"),
        "stderr: {stderr}"
    );
    assert!(!dir.join("report/report.toml").exists());
}

mod sql_checks {
    use ::xtask::bench_outbox::TargetPolicy;
    use litellm_test_suite::pg::TestDb;
    use litellm_test_suite::sql_checks::{
        BacklogArgs, MinuteBucketsArgs, OutboxLagArgs, backlog, outbox_lag, run_backlog,
        run_minute_buckets, run_outbox_lag,
    };

    fn flags(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_owned()).collect()
    }

    #[test]
    fn backlog_arguments_default_to_the_bench_policy_and_refuse_unknown_input() {
        let args = BacklogArgs::parse(&flags(&[
            "backlog",
            "--db-url",
            "postgres://h/litellm_bench_x",
        ]))
        .unwrap();
        assert_eq!(args.policy, TargetPolicy::BenchDatabase);
        let owned = BacklogArgs::parse(&flags(&[
            "backlog",
            "--db-url",
            "postgres://h/litellm_rust_t",
            "--policy",
            "owned-test-case",
        ]))
        .unwrap();
        assert_eq!(owned.policy, TargetPolicy::OwnedTestCase);
        for bad in [
            &["backlog"][..],
            &["other", "--db-url", "postgres://h/x"],
            &[
                "backlog",
                "--db-url",
                "postgres://h/x",
                "--policy",
                "anything",
            ],
            &["backlog", "--db-url", "postgres://h/x", "--extra", "1"],
        ] {
            assert!(BacklogArgs::parse(&flags(bad)).is_err(), "{bad:?}");
        }
    }

    #[tokio::test]
    async fn bench_policy_refuses_a_case_database_and_the_maintenance_database() {
        let db = TestDb::fresh("bench_sql_checks_policy").unwrap();
        let args = BacklogArgs::parse(&flags(&["backlog", "--db-url", &db.url()])).unwrap();
        assert!(run_backlog(&args).await.is_err());
        let maintenance = BacklogArgs::parse(&flags(&[
            "backlog",
            "--db-url",
            "postgres://h/litellm_rust_test",
            "--policy",
            "owned-test-case",
        ]))
        .unwrap();
        assert!(run_backlog(&maintenance).await.is_err());
    }

    #[tokio::test]
    async fn owned_test_case_policy_reads_a_case_database() {
        let db = TestDb::fresh("bench_sql_checks_owned").unwrap();
        let args = BacklogArgs::parse(&flags(&[
            "backlog",
            "--db-url",
            &db.url(),
            "--policy",
            "owned-test-case",
        ]))
        .unwrap();
        let counts = run_backlog(&args).await.unwrap();
        assert_eq!((counts.uncertain, counts.old_non_terminal), (0, 0));
        assert_eq!(counts.to_toml(), "uncertain = 0\nold_non_terminal = 0\n");
    }

    #[tokio::test]
    async fn backlog_counts_nothing_on_a_fresh_ledger() {
        let db = TestDb::fresh("bench_sql_checks_empty").unwrap();
        let pool = db.pool().await.unwrap();
        let counts = backlog(&pool).await.unwrap();
        pool.close().await;
        assert_eq!((counts.uncertain, counts.old_non_terminal), (0, 0));
    }

    fn at(micros: i64) -> jiff::Timestamp {
        jiff::Timestamp::from_microsecond(micros).unwrap()
    }

    /// `count` rows sequenced at `sequenced_us`, the i-th of them enqueued `i` milliseconds earlier.
    async fn log_lags(pool: &sqlx::PgPool, sequenced_us: i64, count: i32, first_seq: i64) {
        sqlx::query!(
            r#"INSERT INTO event_log (seq, event_day, event_id, kind, metadata, sequenced_at, enqueued_at)
               SELECT $3::bigint + i, (timestamptz 'epoch' + $1::bigint * interval '1 microsecond')::date,
                      gen_random_uuid(), 'ops', '{}'::jsonb,
                      timestamptz 'epoch' + $1::bigint * interval '1 microsecond',
                      timestamptz 'epoch' + $1::bigint * interval '1 microsecond' - i * interval '1 millisecond'
                 FROM generate_series(1, $2::int) AS i"#,
            sequenced_us,
            count,
            first_seq
        )
        .execute(pool)
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn outbox_lag_reports_nearest_rank_percentiles_over_real_rows() {
        let db = TestDb::fresh("bench_sql_checks_lag").unwrap();
        let pool = db.pool().await.unwrap();
        let base = 1_773_100_800_000_000_i64;
        log_lags(&pool, base, 100, 0).await;
        // Sequenced outside the window, with a lag that would move both quantiles.
        log_lags(&pool, base + 3_600_000_000, 100, 1000).await;
        sqlx::query!(
            "UPDATE event_log SET enqueued_at = enqueued_at - interval '1 hour' WHERE seq > 1000"
        )
        .execute(&pool)
        .await
        .unwrap();

        let lag = outbox_lag(&pool, at(base), at(base + 1_000_000))
            .await
            .unwrap();
        pool.close().await;
        assert_eq!(lag.events, 100);
        assert_eq!((lag.p50_ms, lag.p99_ms), (50.0, 99.0));
        assert_eq!(
            lag.to_toml(),
            "events = 100\np50_ms = 50.000\np99_ms = 99.000\n"
        );
    }

    #[tokio::test]
    async fn outbox_lag_fails_on_an_empty_window_and_on_negative_lag() {
        let db = TestDb::fresh("bench_sql_checks_lag_refused").unwrap();
        let pool = db.pool().await.unwrap();
        let base = 1_773_100_800_000_000_i64;
        let window = |from: i64| (at(from), at(from + 1_000_000));
        let (from, to) = window(base);
        assert!(
            outbox_lag(&pool, from, to).await.is_err(),
            "no event, no lag"
        );

        log_lags(&pool, base, 3, 0).await;
        sqlx::query!(
            "UPDATE event_log SET enqueued_at = sequenced_at + interval '1 millisecond' WHERE seq = 1"
        )
        .execute(&pool)
        .await
        .unwrap();
        let refused = outbox_lag(&pool, from, to).await.unwrap_err().to_string();
        pool.close().await;
        assert!(
            refused.contains("1 events were sequenced before"),
            "{refused}"
        );
    }

    #[test]
    fn outbox_lag_arguments_need_an_ordered_window_and_refuse_unknown_input() {
        let ok = OutboxLagArgs::parse(&flags(&[
            "outbox-lag",
            "--db-url",
            "postgres://h/litellm_bench_x",
            "--from",
            "2026-03-10T00:00:00Z",
            "--to",
            "2026-03-10T00:05:00Z",
        ]))
        .unwrap();
        assert_eq!(ok.policy, TargetPolicy::BenchDatabase);
        assert!(ok.from < ok.to);
        let url = "postgres://h/x";
        for bad in [
            &["outbox-lag", "--db-url", url][..],
            &[
                "outbox-lag",
                "--db-url",
                url,
                "--from",
                "2026-03-10T00:00:00Z",
            ],
            &[
                "outbox-lag",
                "--db-url",
                url,
                "--from",
                "2026-03-10T00:05:00Z",
                "--to",
                "2026-03-10T00:00:00Z",
            ],
            &[
                "outbox-lag",
                "--db-url",
                url,
                "--from",
                "yesterday",
                "--to",
                "2026-03-10T00:00:00Z",
            ],
            &[
                "backlog",
                "--db-url",
                url,
                "--from",
                "2026-03-10T00:00:00Z",
                "--to",
                "2026-03-10T00:05:00Z",
            ],
        ] {
            assert!(OutboxLagArgs::parse(&flags(bad)).is_err(), "{bad:?}");
        }
    }

    #[tokio::test]
    async fn outbox_lag_refuses_a_case_database_under_the_bench_policy() {
        let db = TestDb::fresh("bench_sql_checks_lag_policy").unwrap();
        let args = OutboxLagArgs::parse(&flags(&[
            "outbox-lag",
            "--db-url",
            &db.url(),
            "--from",
            "2026-03-10T00:00:00Z",
            "--to",
            "2026-03-10T00:05:00Z",
        ]))
        .unwrap();
        assert!(run_outbox_lag(&args).await.is_err());
    }

    #[test]
    fn minute_bucket_arguments_need_an_ordered_window_on_whole_minutes() {
        let ok = MinuteBucketsArgs::parse(&flags(&[
            "async-minute-buckets",
            "--db-url",
            "postgres://h/litellm_bench_x",
            "--from",
            "2026-03-10T00:00:00Z",
            "--to",
            "2026-03-10T00:05:00Z",
        ]))
        .unwrap();
        assert_eq!(ok.policy, TargetPolicy::BenchDatabase);
        assert!(ok.from < ok.to);
        let url = "postgres://h/x";
        for (from, to) in [
            ("2026-03-10T00:05:00Z", "2026-03-10T00:00:00Z"),
            ("2026-03-10T00:00:00Z", "2026-03-10T00:00:00Z"),
            ("2026-03-10T00:00:30Z", "2026-03-10T00:05:00Z"),
            ("2026-03-10T00:00:00Z", "2026-03-10T00:05:00.5Z"),
            ("yesterday", "2026-03-10T00:05:00Z"),
        ] {
            let bad = flags(&[
                "async-minute-buckets",
                "--db-url",
                url,
                "--from",
                from,
                "--to",
                to,
            ]);
            assert!(MinuteBucketsArgs::parse(&bad).is_err(), "{from} {to}");
        }
        for bad in [
            &["async-minute-buckets", "--db-url", url][..],
            &[
                "outbox-lag",
                "--db-url",
                url,
                "--from",
                "2026-03-10T00:00:00Z",
                "--to",
                "2026-03-10T00:05:00Z",
            ],
        ] {
            assert!(MinuteBucketsArgs::parse(&flags(bad)).is_err(), "{bad:?}");
        }
    }

    #[tokio::test]
    async fn minute_buckets_refuse_a_case_database_under_the_bench_policy() {
        let db = TestDb::fresh("bench_sql_checks_buckets_policy").unwrap();
        let args = MinuteBucketsArgs::parse(&flags(&[
            "async-minute-buckets",
            "--db-url",
            &db.url(),
            "--from",
            "2026-03-10T00:00:00Z",
            "--to",
            "2026-03-10T00:05:00Z",
        ]))
        .unwrap();
        assert!(run_minute_buckets(&args).await.is_err());
    }
}

mod seeder {
    use std::collections::{BTreeMap, HashMap};

    use ::xtask::XtaskError;
    use litellm_domain::keys::parse_key;
    use litellm_test_suite::SupportError;
    use litellm_test_suite::bench_dataset::{
        BACKGROUND_KEYS_FILE, HOT_KEYS_FILE, KEYS_PER_TEAM, ORGS, SeedArgs, TEAMS_PER_ORG, build,
        run_seed,
    };
    use litellm_test_suite::dist_dir;
    use litellm_test_suite::pg::TestDb;
    use litellm_test_suite::tenant::TenantFixture;
    use ulid::Ulid;

    fn args(url: &str, keys_out: &std::path::Path, extra: &[&str]) -> SeedArgs {
        let mut flags: Vec<String> = vec![
            "--db-url".to_owned(),
            url.to_owned(),
            "--keys-out".to_owned(),
            keys_out.display().to_string(),
            "--policy".to_owned(),
            "owned-test-case".to_owned(),
        ];
        flags.extend(extra.iter().map(|s| (*s).to_owned()));
        SeedArgs::parse(&flags).unwrap()
    }

    #[tokio::test]
    async fn seeder_refuses_a_database_that_already_has_organizations() {
        let db = TestDb::fresh("bench_seed_occupied").unwrap();
        let pool = db.pool().await.unwrap();
        TenantFixture::insert_org_team_key(&pool).await.unwrap();
        pool.close().await;
        let out = dist_dir("bench_seed_occupied").unwrap().join("keys");
        let err = run_seed(&args(&db.url(), &out, &[])).await.unwrap_err();
        assert!(matches!(err, SupportError::Fixture(_)), "{err}");
        assert!(!out.join(HOT_KEYS_FILE).exists());
        let pool = db.pool().await.unwrap();
        let orgs = litellm_test_suite::bench_dataset::organization_count(&pool)
            .await
            .unwrap();
        pool.close().await;
        assert_eq!(orgs, 1, "the refused run must not have written anything");
    }

    #[tokio::test]
    async fn seeder_refuses_non_bench_database_names() {
        let out = dist_dir("bench_seed_names").unwrap().join("keys");
        let bench_policy = |url: &str| {
            SeedArgs::parse(&[
                "--db-url".to_owned(),
                url.to_owned(),
                "--keys-out".to_owned(),
                out.display().to_string(),
            ])
            .unwrap()
        };
        for name in [
            "litellm_rust_test",
            "litellm_rust_bench_t_01ARZ3NDEKTSV4RRFFQ69G5FAV",
            "litellm_production",
            "postgres",
        ] {
            // The unreachable host proves the refusal comes before any connection.
            let url = format!("postgres://unused.invalid/{name}");
            let err = run_seed(&bench_policy(&url)).await.unwrap_err();
            assert!(
                matches!(err, SupportError::Xtask(XtaskError::ForeignDatabase(_))),
                "{name}: {err}"
            );
        }
        assert!(!out.exists());
    }

    #[test]
    fn background_key_list_is_zipf_weighted_with_s_1() {
        let data = build(7);
        let weights = data.background_key_weights();
        assert_eq!(weights.len(), (ORGS - 1) * TEAMS_PER_ORG * KEYS_PER_TEAM);
        let org_of: HashMap<Ulid, usize> = data
            .orgs
            .iter()
            .enumerate()
            .flat_map(|(i, org)| {
                org.teams
                    .iter()
                    .flat_map(|team| team.keys.iter().map(move |key| (key.id, i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut share: BTreeMap<usize, f64> = BTreeMap::new();
        let mut previous = 0.0;
        for (key, cumulative) in &weights {
            assert!(*cumulative > previous, "cumulative weights must increase");
            *share.entry(org_of[key]).or_default() += cumulative - previous;
            previous = *cumulative;
        }
        assert_eq!(previous, 1.0);
        assert!(
            !share.contains_key(&0),
            "the hot organization is not background"
        );
        assert_eq!(
            share.len(),
            ORGS - 1,
            "every background organization is present"
        );
        for rank in [2usize, 5, 10, 50, 999] {
            let ratio = share[&1] / share[&rank];
            assert!(
                (ratio - rank as f64).abs() < 1e-6 * rank as f64,
                "rank {rank}: ratio {ratio}"
            );
        }
    }

    #[test]
    fn the_keys_of_one_organization_share_its_weight_uniformly() {
        let data = build(7);
        let weights = data.background_key_weights();
        let per_org = TEAMS_PER_ORG * KEYS_PER_TEAM;
        let first_org: Vec<f64> = weights.iter().take(per_org).map(|(_, w)| *w).collect();
        let step = first_org[0];
        for (index, weight) in first_org.iter().enumerate() {
            assert!((weight - step * (index + 1) as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn the_same_seed_builds_the_same_ids() {
        let (a, b, c) = (build(3), build(3), build(4));
        assert_eq!(a.orgs[0].id, b.orgs[0].id);
        assert_ne!(a.orgs[0].id, c.orgs[0].id);
        assert_eq!(a.orgs.len(), ORGS);
    }

    #[tokio::test]
    #[serial_test::serial(pg_heavy)]
    async fn seeding_writes_authenticating_secrets_and_a_report_without_the_url() {
        let db = TestDb::fresh("bench_seed_full").unwrap();
        let out = dist_dir("bench_seed_full").unwrap().join("keys");
        let report = run_seed(&args(&db.url(), &out, &["--seed", "3"]))
            .await
            .unwrap();
        assert_eq!(report.organizations, ORGS);
        assert_eq!(report.keys, ORGS * TEAMS_PER_ORG * KEYS_PER_TEAM);
        assert_eq!(report.hot_keys, TEAMS_PER_ORG * KEYS_PER_TEAM);
        assert_eq!(
            report.background_keys,
            (ORGS - 1) * TEAMS_PER_ORG * KEYS_PER_TEAM
        );
        let text = report.to_toml();
        assert!(!text.contains("postgres://"), "{text}");
        assert!(!text.contains(db.name()), "{text}");

        let hot = std::fs::read_to_string(out.join(HOT_KEYS_FILE)).unwrap();
        let secrets: Vec<&str> = hot.split(',').collect();
        assert_eq!(secrets.len(), report.hot_keys);
        let background = std::fs::read_to_string(out.join(BACKGROUND_KEYS_FILE)).unwrap();
        let lines: Vec<&str> = background.lines().collect();
        assert_eq!(lines.len(), report.background_keys);
        let last: Vec<&str> = lines[lines.len() - 1].split('\t').collect();
        assert_eq!(last[1].parse::<f64>().unwrap(), 1.0);
        assert!(parse_key(last[0]).is_ok());
        assert!(secrets.iter().all(|s| !background.contains(s)));

        let parsed = parse_key(secrets[0]).unwrap();
        let pool = db.pool().await.unwrap();
        let matching = sqlx::query_scalar!(
            r#"SELECT count(*) AS "count!" FROM api_keys WHERE key_hash = $1 AND key_prefix = $2"#,
            parsed.hash.0.as_slice(),
            parsed.prefix.to_string()
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        pool.close().await;
        assert_eq!(matching, 1);
    }
}

mod seed_async_jobs {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use litellm_app::jobs::async_jobs::job_aad;
    use litellm_domain::managed::ManagedId;
    use litellm_infra_secrets::KeyRing;
    use litellm_ports::secrets::{Envelope, KekId};
    use litellm_test_suite::async_job_seed::{SeedJobsArgs, run_seed_jobs};
    use litellm_test_suite::dist_dir;
    use litellm_test_suite::pg::TestDb;
    use litellm_test_suite::sql_checks::minute_buckets;
    use litellm_test_suite::tenant::{FixtureOrg, FixtureTeam, TenantFixture};
    use litellm_util::secret::SecretValue;
    use rand::RngCore;
    use ulid::Ulid;

    fn config(case: &str) -> std::path::PathBuf {
        let mut material = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut material);
        let path = dist_dir(case).unwrap().join("bench.toml");
        std::fs::write(
            &path,
            format!(
                "[kek]\nid = \"bench-kek\"\nmaterial = \"{}\"\n",
                STANDARD.encode(material)
            ),
        )
        .unwrap();
        path
    }

    /// The key ring the seeder builds from the same configuration file.
    fn key_ring(config: &std::path::Path) -> KeyRing {
        let table: toml::Table = std::fs::read_to_string(config).unwrap().parse().unwrap();
        let material = table["kek"]["material"].as_str().unwrap().to_owned();
        KeyRing::from_material(KekId("bench-kek".to_owned()), SecretValue::new(material)).unwrap()
    }

    fn args(db: &TestDb, config: &std::path::Path, count: &str, policy: &str) -> SeedJobsArgs {
        let flags: Vec<String> = [
            "--db-url",
            &db.url(),
            "--count",
            count,
            "--bench-config",
            &config.display().to_string(),
            "--upstream-url",
            "http://127.0.0.1:9/v1",
            "--policy",
            policy,
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        SeedJobsArgs::parse(&flags).unwrap()
    }

    fn orgs(count: usize) -> Vec<FixtureOrg> {
        (0..count)
            .map(|i| FixtureOrg {
                id: Ulid::new(),
                name: format!("seed-jobs-org-{i}"),
                teams: vec![FixtureTeam {
                    id: Ulid::new(),
                    name: format!("seed-jobs-team-{i}"),
                    keys: vec![Ulid::new()],
                }],
            })
            .collect()
    }

    #[test]
    fn the_arguments_need_a_positive_count_and_every_path() {
        let ok = [
            "--db-url",
            "postgres://h/litellm_bench_x",
            "--count",
            "5",
            "--bench-config",
            "b.toml",
            "--upstream-url",
            "http://127.0.0.1:9",
        ];
        let parse = |extra: &[&str], drop: Option<&str>| {
            let mut flags: Vec<String> = ok.iter().map(|s| (*s).to_owned()).collect();
            if let Some(name) = drop {
                let at = flags.iter().position(|f| f == name).unwrap();
                flags.drain(at..at + 2);
            }
            flags.extend(extra.iter().map(|s| (*s).to_owned()));
            SeedJobsArgs::parse(&flags)
        };
        assert!(parse(&[], None).is_ok());
        for name in ["--db-url", "--count", "--bench-config", "--upstream-url"] {
            assert!(parse(&[], Some(name)).is_err(), "{name}");
        }
        assert!(parse(&["--count", "0"], Some("--count")).is_err());
        assert!(parse(&["--policy", "anything"], None).is_err());
        assert!(parse(&["--extra", "1"], None).is_err());
    }

    #[tokio::test]
    async fn seed_async_jobs_refuses_non_bench_databases() {
        let db = TestDb::fresh("seed_jobs_policy").unwrap();
        let cfg = config("seed_jobs_policy");
        let err = run_seed_jobs(&args(&db, &cfg, "1", "bench"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("litellm_rust"), "{err}");
    }

    #[tokio::test]
    async fn seed_async_jobs_needs_seeded_tenants() {
        let db = TestDb::fresh("seed_jobs_empty").unwrap();
        let cfg = config("seed_jobs_empty");
        let err = run_seed_jobs(&args(&db, &cfg, "1", "owned-test-case"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("bench_seed"), "{err}");
    }

    #[tokio::test]
    #[serial_test::serial(pg_heavy)]
    async fn seed_async_jobs_hands_each_job_over_through_accept_async_across_all_organizations() {
        let db = TestDb::fresh("seed_jobs_full").unwrap();
        let pool = db.pool().await.unwrap();
        TenantFixture::insert_tenants(&pool, &orgs(3))
            .await
            .unwrap();
        let cfg = config("seed_jobs_full");
        let report = run_seed_jobs(&args(&db, &cfg, "6", "owned-test-case"))
            .await
            .unwrap();
        assert_eq!((report.jobs, report.organizations), (6, 3));
        let running = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM async_jobs WHERE state = 'running' AND next_poll_at <= now()"#
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(running, 6, "six running jobs, due now");
        let pending = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state = 'async_pending'"#
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(pending, 6, "each job's operation is async_pending");
        let per_org = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM async_jobs j JOIN teams t ON t.id = j.team_id
                GROUP BY t.org_id"#
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(
            per_org,
            [2, 2, 2],
            "the jobs are spread evenly over the organizations"
        );
        let jobs = sqlx::query!(
            r#"SELECT job_id AS "job_id!", team_id AS "team_id!", provider_job_ref AS "sealed!"
                 FROM async_jobs"#
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(jobs.len(), 6);
        let ring = key_ring(&cfg);
        let kek = KekId("bench-kek".to_owned());
        let dek_of = |team: uuid::Uuid| {
            let (pool, ring, kek) = (&pool, &ring, &kek);
            async move {
                let stored = sqlx::query!(
                    r#"SELECT wrapped_dek AS "wrapped!" FROM team_deks WHERE team_id = $1"#,
                    team
                )
                .fetch_one(pool)
                .await
                .unwrap();
                ring.unwrap_data_key(kek, &stored.wrapped).unwrap()
            }
        };
        for job in &jobs {
            let aad = job_aad(&ManagedId::parse(&job.job_id).unwrap());
            assert!(
                !job.sealed.windows(11).any(|w| w == b"batch_bench"),
                "the provider reference is stored sealed"
            );
            let own = dek_of(job.team_id).await;
            let opened = ring.open_with_data_key(&own, &aad, &job.sealed).unwrap();
            assert_eq!(
                opened.as_slice(),
                b"batch_bench",
                "opens with the owning team data key"
            );
            let other = jobs.iter().find(|j| j.team_id != job.team_id).unwrap();
            let foreign = dek_of(other.team_id).await;
            assert!(
                ring.open_with_data_key(&foreign, &aad, &job.sealed)
                    .is_err(),
                "another team's data key must not open the reference"
            );
        }
        pool.close().await;
    }

    #[tokio::test]
    #[serial_test::serial(pg_heavy)]
    async fn minute_buckets_report_the_smallest_bucket() {
        let db = TestDb::fresh("seed_jobs_buckets").unwrap();
        let pool = db.pool().await.unwrap();
        TenantFixture::insert_tenants(&pool, &orgs(2))
            .await
            .unwrap();
        let cfg = config("seed_jobs_buckets");
        run_seed_jobs(&args(&db, &cfg, "6", "owned-test-case"))
            .await
            .unwrap();
        let at_insert = sqlx::query_scalar!(
            r#"SELECT count(*) FILTER (WHERE state_changed_at = created_at) AS "n!" FROM async_jobs"#
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(
            at_insert, 6,
            "an inserted job records its state change at its creation"
        );

        // Three jobs changed state in the first minute, two in the second, one in the third and
        // none in the fourth.
        let base = 1_773_100_800_000_000_i64;
        sqlx::query!(
            "UPDATE async_jobs j
                SET state_changed_at = timestamptz 'epoch'
                    + ($1::bigint + o.slot * 60000000 + 30000000) * interval '1 microsecond'
               FROM (SELECT job_id,
                            CASE WHEN row_number() OVER (ORDER BY job_id) <= 3 THEN 0::bigint
                                 WHEN row_number() OVER (ORDER BY job_id) <= 5 THEN 1::bigint
                                 ELSE 2::bigint END AS slot
                       FROM async_jobs) o
              WHERE o.job_id = j.job_id",
            base
        )
        .execute(&pool)
        .await
        .unwrap();
        let at =
            |minutes: i64| jiff::Timestamp::from_microsecond(base + minutes * 60_000_000).unwrap();

        let busy = minute_buckets(&pool, at(0), at(3)).await.unwrap();
        assert_eq!((busy.minutes, busy.min_per_minute, busy.total), (3, 1, 6));
        assert_eq!(
            busy.to_toml(),
            "minutes = 3\nmin_per_minute = 1\ntotal = 6\n"
        );
        let with_idle = minute_buckets(&pool, at(0), at(4)).await.unwrap();
        assert_eq!(
            (with_idle.minutes, with_idle.min_per_minute, with_idle.total),
            (4, 0, 6),
            "a minute without a state change is a zero bucket"
        );
        let first = minute_buckets(&pool, at(0), at(1)).await.unwrap();
        assert_eq!(
            (first.minutes, first.min_per_minute, first.total),
            (1, 3, 3)
        );
        pool.close().await;
    }
}
