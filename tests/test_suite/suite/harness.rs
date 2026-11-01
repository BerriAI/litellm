use litellm_test_suite::{env::TestEnv, live, pg::TestDb, redis::TestRedis};
use xtask::db::{DbKind, assert_owned_name, owned_db_name};

#[test]
fn database_names_are_namespaced_and_foreign_names_are_refused() {
    let tag = &TestEnv::get().unwrap().workspace_tag;
    assert_eq!(tag.len(), 8);
    let case = owned_db_name(tag, &DbKind::Case(ulid::Ulid::nil()));
    assert_eq!(
        case,
        format!("litellm_rust_{tag}_t_00000000000000000000000000")
    );
    assert!(assert_owned_name(&case).is_ok());
    for foreign in [
        "postgres",
        "trading_system",
        "h_series_futures_trading_test",
        "_sqlx_test_abc",
        "litellm_rust_test",
        "litellm_rust_zzzzzzzz_dev",
    ] {
        assert!(
            matches!(assert_owned_name(foreign), Err(xtask::XtaskError::ForeignDatabase(n)) if n == foreign)
        );
    }
}

#[test]
fn empty_test_db_is_created_reachable_and_dropped() {
    let db = TestDb::empty("harness_empty").unwrap();
    let name = db.name().to_owned();
    let out = std::process::Command::new("psql")
        .args(["-Atc", "select current_database()", &db.url()])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), name);
    drop(db);
    let admin = TestEnv::get().unwrap().pg_admin_url.to_string();
    let out = std::process::Command::new("psql")
        .args([
            "-Atc",
            &format!("select count(*) from pg_database where datname = '{name}'"),
            &admin,
        ])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), "0");
}

#[tokio::test(flavor = "multi_thread")]
async fn redis_keys_are_prefixed_and_cleaned() {
    let other = TestRedis::new("harness_other").unwrap();
    let mut oc = other.connection().await.unwrap();
    let keep = format!("{}keep", other.prefix());
    redis::cmd("SET")
        .arg(&keep)
        .arg("1")
        .query_async::<()>(&mut oc)
        .await
        .unwrap();
    let r = TestRedis::new("harness_redis").unwrap();
    assert!(r.prefix().starts_with(&format!(
        "lgwtest:{}:harness_redis:",
        TestEnv::get().unwrap().workspace_tag
    )));
    let key = format!("{}k", r.prefix());
    let mut c = r.connection().await.unwrap();
    redis::cmd("SET")
        .arg(&key)
        .arg("v")
        .query_async::<()>(&mut c)
        .await
        .unwrap();
    drop(r);
    let exists: i64 = redis::cmd("EXISTS")
        .arg(&key)
        .query_async(&mut oc)
        .await
        .unwrap();
    assert_eq!(exists, 0);
    let kept: i64 = redis::cmd("EXISTS")
        .arg(&keep)
        .query_async(&mut oc)
        .await
        .unwrap();
    assert_eq!(kept, 1);
}

#[test]
fn live_gate_skips_with_reason_in_local_mode_and_fails_in_release() {
    let dir = litellm_test_suite::dist_dir("harness_live").unwrap();
    let log = dir.join("skipped.tsv");
    let missing = ["LITELLM_TEST_NEVER_SET_7F3A"];
    assert!(!live::evaluate(live::TestMode::Local, "harness::x", &missing, &log).unwrap());
    assert_eq!(
        std::fs::read_to_string(&log).unwrap(),
        "harness::x\tmissing: LITELLM_TEST_NEVER_SET_7F3A\n"
    );
    let err = live::evaluate(live::TestMode::Release, "harness::x", &missing, &log).unwrap_err();
    assert!(matches!(
        err,
        litellm_test_suite::SupportError::MissingLiveDependency { .. }
    ));
    assert!(live::evaluate(live::TestMode::Release, "harness::y", &[], &log).unwrap());
}

#[test]
fn skip_log_is_truncated_once_per_process() {
    let path = live::skip_log().unwrap();
    assert!(path.ends_with("dist/test_suite/skipped.tsv"));
    assert!(path.exists());
    assert_eq!(live::skip_log().unwrap(), path); // 同一进程内不再截断
}

#[test]
fn concurrent_skip_records_stay_whole_rows() {
    const THREADS: usize = 16;
    const ROWS_PER_THREAD: usize = 50;
    let dir = litellm_test_suite::dist_dir("harness_live_parallel").unwrap();
    let log = dir.join("skipped.tsv");
    std::fs::File::create(&log).unwrap();
    let long_dep = "LITELLM_TEST_NEVER_SET_".to_owned() + &"X".repeat(2048);
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let (log, long_dep) = (&log, &long_dep);
            scope.spawn(move || {
                for i in 0..ROWS_PER_THREAD {
                    let name = format!("harness::parallel_{t}_{i}");
                    let missing = [long_dep.as_str()];
                    assert!(!live::evaluate(live::TestMode::Local, &name, &missing, log).unwrap());
                }
            });
        }
    });
    let content = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), THREADS * ROWS_PER_THREAD);
    let mut names = std::collections::BTreeSet::new();
    for line in lines {
        let (name, rest) = line.split_once('\t').unwrap();
        assert_eq!(rest, format!("missing: {long_dep}"));
        assert!(names.insert(name.to_owned()), "duplicate row {name}");
    }
}
