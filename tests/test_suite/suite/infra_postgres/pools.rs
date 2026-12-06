use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use futures_util::future::BoxFuture;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_cloud_auth::rds::RdsTokenIssuer;
use litellm_infra_postgres::durability::{self, Durability, DurabilityStatus};
use litellm_infra_postgres::error::PoolError;
use litellm_infra_postgres::pool_auth::{
    DbEndpoint, DbToken, DbTokenSource, PgCredential, RdsIamConfig,
};
use litellm_infra_postgres::pool_watchdog::{PoolWatchdog, RebuildReason, WatchdogConfig};
use litellm_infra_postgres::pools::{PgPools, PoolName, PoolSizes, PoolsConfig, check_iam_url};
use litellm_test_suite::live;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use super::bounded;
use crate::support::capture_logs;

fn config(db: &TestDb) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

async fn sleep_half_second(pool: &PgPool) -> Result<i32, sqlx::Error> {
    sqlx::query_scalar!(r#"SELECT 1 AS "one!" FROM pg_sleep(0.5)"#)
        .fetch_one(pool)
        .await
}

async fn setting(pool: &PgPool, name: &str) -> String {
    sqlx::query_scalar!(r#"SELECT current_setting($1) AS "value!""#, name)
        .fetch_one(pool)
        .await
        .unwrap()
}

#[test]
fn test_pool_sizes_stay_within_budget() {
    let s = test_pool_sizes();
    assert!(s.auth + s.admission + s.admin + s.jobs + s.analytics <= 6);
}

#[test]
fn default_pool_sizes_match_the_design() {
    let s = PoolSizes::default();
    assert_eq!(
        (s.auth, s.admission, s.admin, s.jobs, s.analytics),
        (8, 32, 8, 4, 4)
    );
}

#[tokio::test]
async fn pools_are_isolated() {
    bounded(async {
        let db = TestDb::fresh("pools_are_isolated").unwrap();
        let mut cfg = config(&db);
        cfg.sizes.admin = 1;
        cfg.acquire_timeout = Duration::from_millis(300);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let held = pools.admin().acquire().await.unwrap();
        let started = Instant::now();
        let err = pools.admin().acquire().await.unwrap_err();
        assert!(matches!(err, sqlx::Error::PoolTimedOut), "{err:?}");
        assert!(started.elapsed() >= Duration::from_millis(250));

        let admission = pools.admission().acquire().await.unwrap();
        drop(admission);
        drop(held);
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn analytics_pool_applies_statement_timeout() {
    bounded(async {
        let db = TestDb::fresh("analytics_statement_timeout").unwrap();
        let mut cfg = config(&db);
        cfg.analytics_statement_timeout = Duration::from_millis(200);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let err = sleep_half_second(pools.analytics()).await.unwrap_err();
        let sqlx::Error::Database(db_err) = err else {
            panic!("expected a database error, got {err:?}");
        };
        assert_eq!(db_err.code().as_deref(), Some("57014"));
        assert_eq!(sleep_half_second(pools.admission()).await.unwrap(), 1);
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn admission_pool_applies_its_own_statement_timeout() {
    bounded(async {
        let db = TestDb::fresh("admission_statement_timeout").unwrap();
        let mut cfg = config(&db);
        cfg.admission_statement_timeout = Duration::from_millis(200);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let err = sleep_half_second(pools.admission()).await.unwrap_err();
        let sqlx::Error::Database(db_err) = err else {
            panic!("expected a database error, got {err:?}");
        };
        assert_eq!(db_err.code().as_deref(), Some("57014"));
        assert_eq!(
            setting(pools.admission(), "statement_timeout").await,
            "200ms"
        );
        for other in [pools.auth(), pools.admin(), pools.jobs()] {
            assert_eq!(sleep_half_second(other).await.unwrap(), 1);
        }
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn pooled_sessions_never_lower_synchronous_commit() {
    bounded(async {
        let db = TestDb::fresh("pools_synchronous_commit").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        for pool in [
            pools.auth(),
            pools.admission(),
            pools.admin(),
            pools.jobs(),
            pools.analytics(),
        ] {
            assert_eq!(setting(pool, "synchronous_commit").await, "on");
        }
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn sync_replicated_on_single_node_is_unavailable() {
    bounded(async {
        let db = TestDb::fresh("durability_sync_replicated").unwrap();
        let pool = db.pool().await.unwrap();
        let status = durability::check(&pool, Durability::SyncReplicated)
            .await
            .unwrap();
        let DurabilityStatus::SyncReplicationUnavailable { reason } = status else {
            panic!("expected SyncReplicationUnavailable, got {status:?}");
        };
        assert!(reason.contains("synchronous_standby_names"), "{reason}");
    })
    .await;
}

#[tokio::test]
async fn single_node_dev_is_reported() {
    bounded(async {
        let db = TestDb::fresh("durability_single_node").unwrap();
        let pool = db.pool().await.unwrap();
        let status = durability::check(&pool, Durability::SingleNodeDev)
            .await
            .unwrap();
        assert_eq!(status, DurabilityStatus::SingleNodeDev);
    })
    .await;
}

#[tokio::test]
async fn persist_probe_commits_a_write_transaction() {
    bounded(async {
        let db = TestDb::fresh("persist_probe").unwrap();
        let pool = db.pool().await.unwrap();
        let xid = durability::persist_probe(&pool, Duration::from_secs(2))
            .await
            .unwrap();
        let status = sqlx::query_scalar!(
            r#"SELECT pg_xact_status($1::text::xid8) AS "status""#,
            xid.to_string()
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(status.as_deref(), Some("committed"));
    })
    .await;
}

#[tokio::test]
async fn close_is_bounded_when_a_connection_is_leaked() {
    bounded(async {
        let db = TestDb::fresh("pools_close_bounded").unwrap();
        let mut cfg = config(&db);
        cfg.close_timeout = Duration::from_secs(1);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let leaked = pools.admission().acquire().await.unwrap();
        let started = Instant::now();
        let err = pools.close().await.unwrap_err();
        assert!(
            matches!(err, PoolError::CloseTimeout { pool: "admission" }),
            "{err:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(leaked);
    })
    .await;
}

#[tokio::test]
async fn zero_timeouts_are_rejected() {
    bounded(async {
        let db = TestDb::fresh("pools_zero_timeouts").unwrap();
        let mut cfg = config(&db);
        cfg.close_timeout = Duration::ZERO;
        let err = PgPools::connect(&cfg).await.unwrap_err();
        assert!(matches!(err, PoolError::Config(_)), "{err:?}");

        let mut cfg = config(&db);
        cfg.analytics_statement_timeout = Duration::ZERO;
        let err = PgPools::connect(&cfg).await.unwrap_err();
        assert!(matches!(err, PoolError::Config(_)), "{err:?}");

        let mut cfg = config(&db);
        cfg.admission_statement_timeout = Duration::ZERO;
        let err = PgPools::connect(&cfg).await.unwrap_err();
        assert!(matches!(err, PoolError::Config(_)), "{err:?}");
    })
    .await;
}

#[tokio::test]
async fn single_node_has_no_sync_standby() {
    bounded(async {
        let db = TestDb::fresh("durability_no_standby").unwrap();
        let pool = db.pool().await.unwrap();
        assert!(!durability::has_sync_standby(&pool).await.unwrap());
    })
    .await;
}

// RDS IAM token authentication and the DB health watchdog ([用户裁定 2026-12-06：ruling 92]).
// The token source is faked at the AWS boundary; everything below it runs against the real
// PostgreSQL rig. The rig authenticates local connections with `trust`, so it does not reject a
// wrong password: the tests read the password a pool would send from its connect options, and the
// test role proves the connections are made as the URL's user. Real RDS is
// `rds_iam_pools_connect_to_real_rds_with_a_signed_token` (live debt).

/// Hands out `iam-token-<n>` tokens valid for `validity`, or refuses while `fail` is set.
struct FakeTokens {
    issued: AtomicUsize,
    fail: AtomicBool,
    validity: Duration,
    endpoints: Mutex<Vec<DbEndpoint>>,
}

impl FakeTokens {
    fn new(validity: Duration) -> Arc<FakeTokens> {
        Arc::new(FakeTokens {
            issued: AtomicUsize::new(0),
            fail: AtomicBool::new(false),
            validity,
            endpoints: Mutex::new(Vec::new()),
        })
    }

    fn issued(&self) -> usize {
        self.issued.load(Ordering::SeqCst)
    }
}

impl DbTokenSource for FakeTokens {
    fn issue<'a>(&'a self, endpoint: &'a DbEndpoint) -> BoxFuture<'a, Result<DbToken, String>> {
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err("the AWS identity has no credentials".to_owned());
            }
            self.endpoints
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(endpoint.clone());
            let n = self.issued.fetch_add(1, Ordering::SeqCst);
            Ok(DbToken {
                password: SecretValue::new(format!("iam-token-{n}")),
                expires_at: SystemTime::now() + self.validity,
            })
        })
    }
}

fn iam(source: &Arc<FakeTokens>, refresh_before: Duration) -> PgCredential {
    PgCredential::rds_iam(
        Arc::clone(source) as Arc<dyn DbTokenSource>,
        RdsIamConfig {
            refresh_before,
            retry_interval: Duration::from_secs(1),
        },
    )
    .unwrap()
}

/// The password the next connection of `pool` would send (the connect options' `Debug` names it).
fn password_of(pool: &PgPool) -> String {
    let shown = format!("{:?}", pool.connect_options());
    let start = shown.find("iam-token-").expect("a token password");
    shown[start..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect()
}

/// `db`'s URL with its `user` replaced by `role`.
fn url_as(db: &TestDb, role: &str) -> String {
    let mut url = Url::parse(&db.url()).unwrap();
    let kept: Vec<(String, String)> = url
        .query_pairs()
        .filter(|(name, _)| name != "user")
        .map(|(name, value)| (name.into_owned(), value.into_owned()))
        .collect();
    url.query_pairs_mut()
        .clear()
        .extend_pairs(kept)
        .append_pair("user", role);
    url.to_string()
}

async fn wait_for(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !done() {
        assert!(Instant::now() < deadline, "{what} did not happen in time");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
#[allow(
    clippy::disallowed_methods,
    reason = "the test role's name is only known at run time"
)]
async fn rds_iam_pools_open_each_connection_with_the_current_token_and_keep_open_ones_across_a_refresh()
 {
    bounded(async {
        let db = TestDb::fresh("pools_rds_iam_refresh").unwrap();
        let admin = db.pool().await.unwrap();
        let can_create = sqlx::query_scalar!(
            r#"SELECT rolcreaterole OR rolsuper AS "can!" FROM pg_roles WHERE rolname = current_user"#
        )
        .fetch_one(&admin)
        .await
        .unwrap();
        if !can_create {
            let mode = live::mode().unwrap();
            let log = live::skip_log().unwrap();
            let name = "infra_postgres::pools::rds_iam_pools_open_each_connection_with_the_current_token_and_keep_open_ones_across_a_refresh";
            live::evaluate(mode, name, &["test account with CREATEROLE"], log).unwrap();
            return;
        }
        let role = format!("lgw_t_{}_iam", Ulid::new().to_string().to_lowercase());
        sqlx::raw_sql(&format!(
            "CREATE ROLE {role} LOGIN PASSWORD 'iam-token-0'; GRANT CONNECT ON DATABASE {} TO {role};",
            db.name()
        ))
        .execute(&admin)
        .await
        .unwrap();

        let source = FakeTokens::new(Duration::from_secs(3));
        let mut cfg = config(&db);
        cfg.url = SecretValue::new(url_as(&db, &role));
        let pools = PgPools::connect_with(&cfg, iam(&source, Duration::from_secs(2)))
            .await
            .unwrap();
        assert_eq!(source.issued(), PoolName::ALL.len(), "one token per pool");
        for name in PoolName::ALL {
            assert!(password_of(pools.pool(name)).starts_with("iam-token-"));
        }
        let user = sqlx::query_scalar!(r#"SELECT current_user AS "user!""#)
            .fetch_one(pools.admission())
            .await
            .unwrap();
        assert_eq!(user, role, "connections are made as the URL's user");
        assert!(
            source
                .endpoints
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .all(|endpoint| endpoint.user == role),
            "tokens are issued for the URL's user"
        );
        let first = password_of(pools.admin());
        let mut held = pools.admin().acquire().await.unwrap();
        let held_pid = sqlx::query_scalar!("SELECT pg_backend_pid() AS \"pid!\"")
            .fetch_one(&mut *held)
            .await
            .unwrap();

        // The tokens expire after 3 s and are replaced 2 s early.
        wait_for("the refresh", || source.issued() >= 2 * PoolName::ALL.len()).await;
        wait_for("the new token installed", || password_of(pools.admin()) != first).await;
        let pid = sqlx::query_scalar!("SELECT pg_backend_pid() AS \"pid!\"")
            .fetch_one(&mut *held)
            .await
            .unwrap();
        assert_eq!(pid, held_pid, "an open connection is kept across the refresh");
        drop(held);
        let user = sqlx::query_scalar!(r#"SELECT current_user AS "user!""#)
            .fetch_one(pools.analytics())
            .await
            .unwrap();
        assert_eq!(user, role);
        pools.close().await.unwrap();
        sqlx::raw_sql(&format!("DROP OWNED BY {role}; DROP ROLE {role};"))
            .execute(&admin)
            .await
            .unwrap();
    })
    .await;
}

#[tokio::test]
async fn a_token_that_cannot_be_issued_refuses_the_connection_and_never_falls_back_to_a_password() {
    bounded(async {
        let db = TestDb::fresh("pools_rds_iam_refused").unwrap();
        let source = FakeTokens::new(Duration::from_secs(900));
        source.fail.store(true, Ordering::SeqCst);
        let credential = iam(&source, Duration::from_secs(180));
        let err = PgPools::connect_with(&config(&db), credential.clone())
            .await
            .unwrap_err();
        let PoolError::IamToken(reason) = &err else {
            panic!("expected an iam token refusal, got {err:?}");
        };
        assert!(reason.contains("no credentials"), "{reason}");
        assert!(err.to_string().contains("refused"), "{err}");
        let options: sqlx::postgres::PgConnectOptions = db.url().parse().unwrap();
        assert!(matches!(
            credential.options(options).await,
            Err(PoolError::IamToken(_))
        ));

        let expired = FakeTokens::new(Duration::ZERO);
        let err = PgPools::connect_with(&config(&db), iam(&expired, Duration::from_secs(180)))
            .await
            .unwrap_err();
        assert!(matches!(err, PoolError::IamToken(_)), "{err:?}");
        assert!(
            PgCredential::rds_iam(
                Arc::clone(&source) as Arc<dyn DbTokenSource>,
                RdsIamConfig {
                    refresh_before: Duration::ZERO,
                    retry_interval: Duration::from_secs(1),
                },
            )
            .is_err()
        );
    })
    .await;
}

#[tokio::test]
async fn a_failed_refresh_keeps_the_previous_token_and_is_reported_then_retried() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let db = TestDb::fresh("pools_rds_iam_refresh_failed").unwrap();
        let source = FakeTokens::new(Duration::from_secs(3));
        let pools = PgPools::connect_with(&config(&db), iam(&source, Duration::from_secs(2)))
            .await
            .unwrap();
        let first = password_of(pools.jobs());
        source.fail.store(true, Ordering::SeqCst);
        wait_for("the failed refresh", || {
            logs.text().contains("db_iam_token_refresh_failed")
        })
        .await;
        assert_eq!(
            password_of(pools.jobs()),
            first,
            "no pool changed its credential"
        );
        let issued = source.issued();
        source.fail.store(false, Ordering::SeqCst);
        wait_for("the retry", || {
            source.issued() >= issued + PoolName::ALL.len()
        })
        .await;
        wait_for("the new token installed", || {
            password_of(pools.jobs()) != first
        })
        .await;
        assert!(
            !logs.text().contains("iam-token-"),
            "a token never reaches a log line"
        );
        pools.close().await.unwrap();
    })
    .await;
}

/// [协调方按推荐裁定 2026-12-06：ruling 105] A pool set that is dropped without `close` (a
/// one-shot command) stops its token refresh with its last handle: no token is issued afterwards.
#[tokio::test]
async fn dropping_every_handle_of_a_pool_set_stops_its_token_refresh() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let db = TestDb::fresh("pools_rds_iam_dropped").unwrap();
        let source = FakeTokens::new(Duration::from_secs(3));
        let pools = PgPools::connect_with(&config(&db), iam(&source, Duration::from_secs(2)))
            .await
            .unwrap();
        let clone = pools.clone();
        wait_for("the first refresh", || {
            source.issued() >= 2 * PoolName::ALL.len()
        })
        .await;
        drop(pools);
        assert!(
            !logs.text().contains("db_iam_token_refresh_stopped"),
            "a remaining clone keeps the refresh running"
        );
        drop(clone);
        wait_for("the refresh to stop", || {
            logs.text().contains("db_iam_token_refresh_stopped")
        })
        .await;
        let issued = source.issued();
        // Without the stop a refresh would run every second (3 s tokens replaced 2 s early).
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert_eq!(
            source.issued(),
            issued,
            "no token is issued after the last handle dropped"
        );
    })
    .await;
}

#[test]
fn rds_iam_urls_carry_no_password_and_ask_for_tls() {
    let check = |url: &str| check_iam_url(&SecretValue::new(url));
    for refused in [
        "postgres://app:secret-pw@db.example:5432/app?sslmode=require",
        "postgres://app@db.example:5432/app?sslmode=require&password=secret-pw",
        "postgres://app@db.example:5432/app",
        "postgres://app@db.example:5432/app?sslmode=prefer",
        "postgres://app@db.example:5432/app?sslmode=disable",
    ] {
        let err = check(refused).unwrap_err();
        assert!(matches!(err, PoolError::Config(_)), "{refused}: {err:?}");
        assert!(!err.to_string().contains("secret-pw"), "{err}");
    }
    assert!(matches!(
        check("mysql://app@db.example/app?sslmode=require"),
        Err(PoolError::InvalidUrl)
    ));
    for accepted in [
        "postgres://app@db.example:5432/app?sslmode=require",
        "postgresql://app@db.example/app?sslmode=verify-full",
    ] {
        check(accepted).unwrap();
    }
}

fn watchdog_config(cooldown: Duration) -> WatchdogConfig {
    WatchdogConfig {
        interval: Duration::from_secs(2),
        probe_timeout: Duration::from_secs(1),
        cooldown,
    }
}

async fn backend_pid(pool: &PgPool) -> i32 {
    sqlx::query_scalar!("SELECT pg_backend_pid() AS \"pid!\"")
        .fetch_one(pool)
        .await
        .unwrap()
}

#[tokio::test]
async fn rebuilding_a_pool_replaces_idle_connections_and_keeps_one_in_use_until_it_returns() {
    bounded(async {
        let db = TestDb::fresh("pools_rebuild").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let before = backend_pid(pools.admin()).await;
        assert_eq!(
            backend_pid(pools.admin()).await,
            before,
            "an idle connection is reused"
        );
        pools.rebuild(PoolName::Admin);
        assert_ne!(
            backend_pid(pools.admin()).await,
            before,
            "the idle connection was replaced"
        );

        let mut in_use = pools.jobs().acquire().await.unwrap();
        let held = sqlx::query_scalar!("SELECT pg_backend_pid() AS \"pid!\"")
            .fetch_one(&mut *in_use)
            .await
            .unwrap();
        pools.rebuild(PoolName::Jobs);
        let still = sqlx::query_scalar!("SELECT pg_backend_pid() AS \"pid!\"")
            .fetch_one(&mut *in_use)
            .await
            .unwrap();
        assert_eq!(still, held, "a connection in use is not dropped");
        drop(in_use);
        assert_ne!(
            backend_pid(pools.jobs()).await,
            held,
            "it is replaced once returned"
        );
        assert!(
            PoolWatchdog::new(
                pools.clone(),
                WatchdogConfig {
                    interval: Duration::from_secs(1),
                    probe_timeout: Duration::from_secs(1),
                    cooldown: Duration::from_secs(1),
                }
            )
            .is_err(),
            "the probe must time out within the interval"
        );
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn the_watchdog_rebuilds_every_pool_whose_probe_fails_once_per_cooldown() {
    bounded(async {
        let db = TestDb::fresh("pools_watchdog_unreachable").unwrap();
        let mut cfg = config(&db);
        cfg.acquire_timeout = Duration::from_millis(500);
        let pools = PgPools::connect(&cfg).await.unwrap();
        let mut watchdog =
            PoolWatchdog::new(pools.clone(), watchdog_config(Duration::from_secs(60))).unwrap();
        assert!(
            watchdog.check().await.is_empty(),
            "healthy pools are left alone"
        );

        let (closed, _) = db.close_to_new_connections().await.unwrap();
        let rebuilt = watchdog.check().await;
        let names: Vec<PoolName> = rebuilt.iter().map(|r| r.pool).collect();
        assert_eq!(names, PoolName::ALL.to_vec(), "{rebuilt:?}");
        assert!(
            rebuilt
                .iter()
                .all(|r| matches!(r.reason, RebuildReason::Unreachable(_))),
            "{rebuilt:?}"
        );
        assert!(
            watchdog.check().await.is_empty(),
            "a pool is rebuilt at most once per cooldown"
        );
        closed.reopen().await.unwrap();
        assert!(watchdog.check().await.is_empty());
        assert!(backend_pid(pools.admission()).await > 0);
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn a_primary_pool_whose_sessions_turn_read_only_is_rebuilt_with_a_doubling_backoff() {
    bounded(async {
        let db = TestDb::fresh("pools_watchdog_read_only").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        let mut watchdog = PoolWatchdog::new(pools.clone(), watchdog_config(Duration::from_secs(60)))
            .unwrap();
        let admin = db.pool().await.unwrap();
        sqlx::query!(
            "DO $$ BEGIN
               EXECUTE format('ALTER DATABASE %I SET default_transaction_read_only = on', current_database());
             END $$"
        )
        .execute(&admin)
        .await
        .unwrap();
        // Sessions opened from now on are read only, as after a failover to a replica.
        for name in PoolName::ALL {
            pools.rebuild(name);
        }
        let rebuilt = watchdog.check().await;
        assert_eq!(rebuilt.len(), PoolName::ALL.len(), "{rebuilt:?}");
        assert!(rebuilt.iter().all(|r| r.reason == RebuildReason::ReadOnly), "{rebuilt:?}");
        assert!(
            watchdog.check().await.is_empty(),
            "the next rebuild waits twice the cooldown"
        );

        sqlx::query!(
            "DO $$ BEGIN
               EXECUTE format('ALTER DATABASE %I RESET default_transaction_read_only', current_database());
             END $$"
        )
        .execute(&admin)
        .await
        .unwrap();
        for name in PoolName::ALL {
            pools.rebuild(name);
        }
        assert!(watchdog.check().await.is_empty(), "writable sessions are healthy");
        pools.close().await.unwrap();
    })
    .await;
}

/// Live debt: real RDS with a token signed by the host's AWS identity.
#[tokio::test]
async fn rds_iam_pools_connect_to_real_rds_with_a_signed_token() {
    let Some(env) = live::require(
        "infra_postgres::pools::rds_iam_pools_connect_to_real_rds_with_a_signed_token",
        &[
            "LITELLM_TEST_AWS_REGION",
            "LITELLM_TEST_RDS_HOST",
            "LITELLM_TEST_RDS_PORT",
            "LITELLM_TEST_RDS_USER",
            "LITELLM_TEST_RDS_DB",
        ],
    )
    .unwrap() else {
        return;
    };
    let region = &env["LITELLM_TEST_AWS_REGION"];
    let url = format!(
        "postgres://{}@{}:{}/{}?sslmode=require",
        env["LITELLM_TEST_RDS_USER"],
        env["LITELLM_TEST_RDS_HOST"],
        env["LITELLM_TEST_RDS_PORT"],
        env["LITELLM_TEST_RDS_DB"]
    );
    let url = SecretValue::new(url);
    check_iam_url(&url).unwrap();
    let auth = AwsAuth::new(AwsAuthConfig {
        region: region.clone(),
        static_keys: None,
        role_arn: None,
        external_id: None,
    })
    .unwrap();
    let issuer = RdsTokenIssuer::new(Arc::new(auth), region).unwrap();
    let credential = PgCredential::rds_iam(
        Arc::new(SignedTokens(issuer)),
        RdsIamConfig {
            refresh_before: Duration::from_secs(180),
            retry_interval: Duration::from_secs(30),
        },
    )
    .unwrap();
    let cfg = PoolsConfig {
        url,
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-rds-iam".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect_with(&cfg, credential).await.unwrap();
    assert!(backend_pid(pools.admin()).await > 0);
    pools.close().await.unwrap();
}

/// The signer of `infra-cloud-auth` as a token source, as the server wires it.
struct SignedTokens(RdsTokenIssuer);

impl DbTokenSource for SignedTokens {
    fn issue<'a>(&'a self, endpoint: &'a DbEndpoint) -> BoxFuture<'a, Result<DbToken, String>> {
        Box::pin(async move {
            let (password, expires_at) = self
                .0
                .issue(&endpoint.host, endpoint.port, &endpoint.user)
                .await
                .map_err(|error| error.to_string())?;
            Ok(DbToken {
                password,
                expires_at,
            })
        })
    }
}
