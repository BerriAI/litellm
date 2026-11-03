mod faults;
mod replay;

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

#[test]
fn span_capture_records_fields() {
    let capture = litellm_test_suite::spans::SpanCapture::install();
    {
        let span = tracing::info_span!(
            "billing.admit_txn",
            db.statements = 5_u64,
            db.statements_after_lock = 1_u64
        );
        let _entered = span.enter();
    }
    {
        let late = tracing::info_span!("billing.admit_txn", db.statements = tracing::field::Empty);
        late.record("db.statements", 7_u64);
    }
    tracing::info_span!("billing.other", db.statements = 9_u64);
    let closed = capture.closed("billing.admit_txn");
    assert_eq!(closed.len(), 2);
    assert_eq!(closed[0]["db.statements"], "5");
    assert_eq!(closed[0]["db.statements_after_lock"], "1");
    assert_eq!(closed[1]["db.statements"], "7");
    assert_eq!(capture.closed("billing.other").len(), 1);
    assert!(capture.closed("never.opened").is_empty());
}

async fn probe_connection(url: &str, application_name: &str) -> sqlx::PgConnection {
    use sqlx::{ConnectOptions, postgres::PgConnectOptions};
    use std::str::FromStr;
    PgConnectOptions::from_str(url)
        .unwrap()
        .application_name(application_name)
        .connect()
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn terminate_own_backends_spares_other_databases() {
    use sqlx::Connection;
    let a = TestDb::empty("harness_term_a").unwrap();
    let b = TestDb::empty("harness_term_b").unwrap();
    let mut conn_a = probe_connection(&a.url(), "p2_term_probe").await;
    let mut conn_b = probe_connection(&b.url(), "p2_term_probe").await;
    conn_a.ping().await.unwrap();
    conn_b.ping().await.unwrap();
    let killed = litellm_test_suite::pg::terminate_own_backends(&a, "p2_term_probe")
        .await
        .unwrap();
    assert_eq!(killed, 1);
    sqlx::query_scalar!("SELECT 1 AS \"n!\"")
        .fetch_one(&mut conn_b)
        .await
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while sqlx::query_scalar!("SELECT 1 AS \"n!\"")
        .fetch_one(&mut conn_a)
        .await
        .is_ok()
    {
        assert!(std::time::Instant::now() < deadline, "A was not terminated");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let again = litellm_test_suite::pg::terminate_own_backends(&b, "p2_no_such_app")
        .await
        .unwrap();
    assert_eq!(again, 0);
}

fn redis_client() -> litellm_infra_redis::RedisClient {
    use litellm_infra_redis::{RedisConfig, RedisMode};
    let url = TestEnv::get().unwrap().redis_url.clone();
    litellm_infra_redis::RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
        url: litellm_util::secret::SecretValue::new(url),
    }))
}

#[tokio::test(flavor = "multi_thread")]
async fn kill_client_only_kills_given_connection() {
    use litellm_infra_redis::{RedisError, Script};
    let r = TestRedis::new("harness_kill").unwrap();
    let (c1, c2) = (redis_client(), redis_client());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while c1.ping().await.is_err() || c2.ping().await.is_err() {
        assert!(
            std::time::Instant::now() < deadline,
            "clients never came up"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let (id1, id2) = (
        c1.connection_id().await.unwrap(),
        c2.connection_id().await.unwrap(),
    );
    assert_ne!(id1, id2);
    litellm_test_suite::redis::kill_client(&r, id1)
        .await
        .unwrap();
    c2.ping().await.unwrap();
    let script = Script::new("return 1");
    let key = format!("{}{{k}}", r.prefix());
    let outcome = c1.eval(&script, &[key], &[]).await;
    assert!(matches!(outcome, Err(RedisError::Down)), "{outcome:?}");
    assert!(
        litellm_test_suite::redis::kill_client(&r, id1)
            .await
            .is_err(),
        "killing a gone id must be reported"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn unlink_case_keys_keeps_other_prefixes() {
    let mine = TestRedis::new("harness_unlink_mine").unwrap();
    let other = TestRedis::new("harness_unlink_other").unwrap();
    let mut conn = mine.connection().await.unwrap();
    for i in 0..3 {
        redis::cmd("SET")
            .arg(format!("{}k{i}", mine.prefix()))
            .arg("v")
            .query_async::<()>(&mut conn)
            .await
            .unwrap();
    }
    let foreign = format!("{}keep", other.prefix());
    redis::cmd("SET")
        .arg(&foreign)
        .arg("v")
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    assert_eq!(
        litellm_test_suite::redis::unlink_case_keys(&mine)
            .await
            .unwrap(),
        3
    );
    let exists: i64 = redis::cmd("EXISTS")
        .arg(&foreign)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(exists, 1);
    assert_eq!(
        litellm_test_suite::redis::unlink_case_keys(&mine)
            .await
            .unwrap(),
        0
    );
}
