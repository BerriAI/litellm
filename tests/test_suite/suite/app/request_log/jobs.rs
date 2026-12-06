//! The request log jobs over real PostgreSQL (plan P10 Task 32; design §8.16, §8.26.4, §8.26.5).

// The partition checks read the catalog and create partitions by name: DDL, not checked queries.
#![allow(clippy::disallowed_methods)]

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::jobs::Job;
use litellm_app::request_log::jobs::{
    RequestLogErasure, RequestLogPartitions, RequestLogRetention, RequestLogRetentionJob,
    RequestLogShortRetention,
};
use litellm_domain::ids::{InstanceId, OrgId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::partitions::PgPartitionMaintenance;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::request_log::PgRequestLogMaintenance;
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobLock, LeaderLease};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

struct Now;
impl Clock for Now {
    fn now(&self) -> Timestamp {
        Timestamp::now()
    }
}

struct Rig {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    lock: PgJobLock,
}

async fn rig(case: &str) -> Rig {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-request-log-jobs".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let lock = PgJobLock::connect(
        &SecretValue::new(db.url()),
        InstanceId::new(Ulid::new()),
        &pools,
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    Rig {
        _db: db,
        pool,
        pools,
        lock,
    }
}

async fn lease(rig: &Rig, job: &impl Job) -> LeaderLease {
    rig.lock.try_acquire(Job::name(job)).await.unwrap().unwrap()
}

async fn log_row(
    pool: &PgPool,
    org: Option<OrgId>,
    user: Option<UserId>,
    days_ago: i64,
    body: bool,
) -> String {
    let id = format!("req_{}", Ulid::new());
    let at = Timestamp::now()
        .checked_sub(SignedDuration::from_hours(24 * days_ago))
        .unwrap()
        .as_microsecond();
    sqlx::query!(
        r#"INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, org_id, user_id,
                                     client_ip, user_agent, body_stored, session_id, trace_id, tags,
                                     error_message)
           VALUES ($1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond', 'inference', 'chat', 'success',
                   $3, $4, '10.0.0.9'::inet, 'ua', $5,
                   'session-1', 'trace-1', ARRAY['tag'], 'error text')"#,
        id,
        at,
        org.map(|o| to_uuid(o.ulid())),
        user.map(|u| to_uuid(u.ulid())),
        body
    )
    .execute(pool)
    .await
    .unwrap();
    if body {
        sqlx::query!(
            r#"INSERT INTO request_log_bodies (started_at, request_id, team_id, dek_id, truncated)
               VALUES (timestamptz 'epoch' + $2::bigint * interval '1 microsecond', $1, $3, 'team', false)"#,
            id,
            at,
            to_uuid(Ulid::new())
        )
        .execute(pool)
        .await
        .unwrap();
    }
    id
}

async fn org(pool: &PgPool, name: &str, retention_days: Option<i32>) -> OrgId {
    let id = OrgId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO organizations (id, name, request_log_retention_days) VALUES ($1, $2, $3)",
        to_uuid(id.ulid()),
        name,
        retention_days
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn count(pool: &PgPool, org: OrgId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM request_logs WHERE org_id = $1"#,
        to_uuid(org.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn partitions_ensure_creates_7_days_and_3_months_idempotently() {
    let r = rig("rl_jobs_partitions").await;
    let job = RequestLogPartitions {
        repo: PgPartitionMaintenance::new(
            &r.pools,
            Duration::from_millis(500),
            std::sync::Arc::new(UlidGen),
        ),
    };
    let lease = lease(&r, &job).await;
    job.run_once(&lease).await.unwrap();
    job.run_once(&lease).await.unwrap();
    let named = |table: &str, digits: usize| {
        let table = table.to_owned();
        let pool = r.pool.clone();
        async move {
            sqlx::query_scalar::<_, i64>(
                "SELECT count(*) FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid \
                  WHERE i.inhparent = $1::text::regclass AND c.relname ~ ('^' || $1 || '_p[0-9]{' || $2 || '}$')",
            )
            .bind(table)
            .bind(digits as i32)
            .fetch_one(&pool)
            .await
            .unwrap()
        }
    };
    assert_eq!(named("request_logs", 8).await, 8, "today and 7 days ahead");
    assert_eq!(named("request_log_bodies", 8).await, 8);
    for t in [
        "request_rollups",
        "tool_call_rollups",
        "deployment_health_checks",
    ] {
        assert_eq!(named(t, 6).await, 4, "this month and 3 ahead: {t}");
    }
}

#[tokio::test]
async fn retention_drops_only_partitions_older_than_the_policy_and_never_the_default_partition() {
    let r = rig("rl_jobs_retention").await;
    let old = Timestamp::now()
        .checked_sub(SignedDuration::from_hours(24 * 40))
        .unwrap();
    let recent = Timestamp::now()
        .checked_sub(SignedDuration::from_hours(24 * 5))
        .unwrap();
    for at in [old, recent] {
        let day = at.to_zoned(jiff::tz::TimeZone::UTC).date();
        let start = day.to_zoned(jiff::tz::TimeZone::UTC).unwrap().timestamp();
        let end = start.checked_add(SignedDuration::from_hours(24)).unwrap();
        sqlx::query(&format!(
            "CREATE TABLE request_logs_p{} PARTITION OF request_logs FOR VALUES FROM ('{}') TO ('{}')",
            day.strftime("%Y%m%d"),
            start,
            end
        ))
        .execute(&r.pool)
        .await
        .unwrap();
    }
    let job = RequestLogRetentionJob {
        repo: PgPartitionMaintenance::new(
            &r.pools,
            Duration::from_millis(500),
            std::sync::Arc::new(UlidGen),
        ),
        clock: Now,
        retention: RequestLogRetention::default(),
    };
    let lease = lease(&r, &job).await;
    job.run_once(&lease).await.unwrap();
    let names = sqlx::query_scalar::<_, String>(
        "SELECT c.relname::text FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid \
          WHERE i.inhparent = 'request_logs'::regclass ORDER BY 1",
    )
    .fetch_all(&r.pool)
    .await
    .unwrap();
    assert_eq!(names.len(), 2, "{names:?}");
    assert!(names.contains(&"request_logs_default".to_owned()));
    assert!(names.contains(&format!(
        "request_logs_p{}",
        recent.to_zoned(jiff::tz::TimeZone::UTC).date().strftime("%Y%m%d")
    )));
}

/// Design A.3.10 #3 (`cleanup_old_spend_logs`): the health-check records are cleaned by their
/// retention (`RequestLogRetention::health_days`, 90 by default). A month partition of
/// `deployment_health_checks` that ended before the cutoff is dropped with its rows; the month
/// that holds today's checks, and the DEFAULT partition, stay with theirs.
#[tokio::test]
async fn health_check_partitions_past_their_retention_are_dropped_and_the_current_month_keeps_its_records()
 {
    let r = rig("rl_jobs_health_retention").await;
    let utc = jiff::tz::TimeZone::UTC;
    let this_month = Timestamp::now().to_zoned(utc.clone()).date().first_of_month();
    let old_month = this_month.checked_sub(jiff::Span::new().months(5)).unwrap();
    for month in [old_month, this_month] {
        let start = month.to_zoned(utc.clone()).unwrap().timestamp();
        let end = month
            .checked_add(jiff::Span::new().months(1))
            .unwrap()
            .to_zoned(utc.clone())
            .unwrap()
            .timestamp();
        sqlx::query(&format!(
            "CREATE TABLE deployment_health_checks_p{} PARTITION OF deployment_health_checks \
             FOR VALUES FROM ('{start}') TO ('{end}')",
            month.strftime("%Y%m"),
        ))
        .execute(&r.pool)
        .await
        .unwrap();
        // One check recorded inside the month (its 2nd day, so it is inside the range).
        sqlx::query(&format!(
            "INSERT INTO deployment_health_checks (check_id, deployment_id, checked_at, source, status) \
             VALUES ('{}', '{}', '{}'::timestamptz + interval '1 day', 'probe', 'healthy')",
            to_uuid(Ulid::new()),
            to_uuid(Ulid::new()),
            start
        ))
        .execute(&r.pool)
        .await
        .unwrap();
    }
    let job = RequestLogRetentionJob {
        repo: PgPartitionMaintenance::new(
            &r.pools,
            Duration::from_millis(500),
            std::sync::Arc::new(UlidGen),
        ),
        clock: Now,
        retention: RequestLogRetention::default(),
    };
    let lease = lease(&r, &job).await;
    job.run_once(&lease).await.unwrap();
    let names = sqlx::query_scalar::<_, String>(
        "SELECT c.relname::text FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid \
          WHERE i.inhparent = 'deployment_health_checks'::regclass ORDER BY 1",
    )
    .fetch_all(&r.pool)
    .await
    .unwrap();
    assert_eq!(
        names,
        vec![
            "deployment_health_checks_default".to_owned(),
            format!("deployment_health_checks_p{}", this_month.strftime("%Y%m")),
        ],
        "the month five months back is past the 90-day retention"
    );
    let left = sqlx::query_scalar::<_, i64>("SELECT count(*) FROM deployment_health_checks")
        .fetch_one(&r.pool)
        .await
        .unwrap();
    assert_eq!(left, 1, "only the current month's health check is kept");
}

#[tokio::test]
async fn org_short_retention_deletes_in_batches_without_touching_other_orgs() {
    let r = rig("rl_jobs_short").await;
    let short = org(&r.pool, "short", Some(1)).await;
    let normal = org(&r.pool, "normal", None).await;
    for _ in 0..3 {
        log_row(&r.pool, Some(short), None, 3, true).await;
        log_row(&r.pool, Some(normal), None, 3, true).await;
    }
    let fresh = log_row(&r.pool, Some(short), None, 0, false).await;
    let job = RequestLogShortRetention {
        repo: PgRequestLogMaintenance::new(&r.pools),
        clock: Now,
        retention: RequestLogRetention::default(),
    };
    let lease = lease(&r, &job).await;
    job.run_once(&lease).await.unwrap();
    assert_eq!(
        count(&r.pool, short).await,
        1,
        "only the row inside its day is left: {fresh}"
    );
    assert_eq!(count(&r.pool, normal).await, 3);
    let bodies = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM request_log_bodies"#)
        .fetch_one(&r.pool)
        .await
        .unwrap();
    assert_eq!(
        bodies, 3,
        "the short organization's bodies went with its rows"
    );
}

#[tokio::test]
async fn erasure_nulls_identifiers_deletes_bodies_resumes_and_never_touches_another_org() {
    let r = rig("rl_jobs_erasure").await;
    let (a, b) = (org(&r.pool, "a", None).await, org(&r.pool, "b", None).await);
    let user = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, 'e@example.test')",
        to_uuid(user.ulid())
    )
    .execute(&r.pool)
    .await
    .unwrap();
    for _ in 0..3 {
        log_row(&r.pool, Some(a), Some(user), 0, true).await;
    }
    let other = log_row(&r.pool, Some(b), Some(user), 0, true).await;
    for (rollup_org, rows) in [(a, 5_i64), (b, 7_i64)] {
        for (rollup_user, n) in [(Some(user), rows), (None, 1_i64)] {
            sqlx::query!(
                r#"INSERT INTO request_rollups (day, org_id, user_id, route_family, http_status, requests)
                   VALUES (current_date, $1, $2, 'chat', 200, $3)"#,
                to_uuid(rollup_org.ulid()),
                rollup_user.map(|u| to_uuid(u.ulid())),
                n
            )
            .execute(&r.pool)
            .await
            .unwrap();
        }
    }
    let request = Ulid::new();
    sqlx::query!(
        "INSERT INTO request_log_erasures (id, requested_by, org_id, user_id, state) VALUES ($1, 'tester', $2, $3, 'pending')",
        to_uuid(request),
        to_uuid(a.ulid()),
        to_uuid(user.ulid())
    )
    .execute(&r.pool)
    .await
    .unwrap();
    let job = RequestLogErasure {
        repo: PgRequestLogMaintenance::new(&r.pools),
        ids: UlidGen,
    };
    let lease = lease(&r, &job).await;
    job.run_once(&lease).await.unwrap();
    job.run_once(&lease).await.unwrap();
    let left = sqlx::query!(
        r#"SELECT count(*) FILTER (WHERE user_id IS NOT NULL) AS "named!",
                  count(*) FILTER (WHERE client_ip IS NOT NULL OR user_agent IS NOT NULL) AS "traced!"
             FROM request_logs WHERE org_id = $1"#,
        to_uuid(a.ulid())
    )
    .fetch_one(&r.pool)
    .await
    .unwrap();
    assert_eq!((left.named, left.traced), (0, 0));
    let fields = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM request_logs
            WHERE org_id = $1 AND (session_id IS NOT NULL OR trace_id IS NOT NULL OR tags IS NOT NULL
                                   OR error_message IS NOT NULL OR key_id IS NOT NULL)"#,
        to_uuid(a.ulid())
    )
    .fetch_one(&r.pool)
    .await
    .unwrap();
    assert_eq!(fields, 0, "no identifying text field survives the erasure");
    let rollup = |org: OrgId, named: bool| {
        let pool = r.pool.clone();
        async move {
            sqlx::query_scalar!(
                r#"SELECT COALESCE(sum(requests), 0)::bigint AS "n!" FROM request_rollups
                    WHERE org_id = $1 AND (user_id IS NOT NULL) = $2"#,
                to_uuid(org.ulid()),
                named
            )
            .fetch_one(&pool)
            .await
            .unwrap()
        }
    };
    assert_eq!(
        rollup(a, true).await,
        0,
        "the user is gone from the rollups of its organization"
    );
    assert_eq!(
        rollup(a, false).await,
        6,
        "the counts are kept, merged into the row without a user"
    );
    assert_eq!(
        (rollup(b, true).await, rollup(b, false).await),
        (7, 1),
        "another organization is untouched"
    );
    let state = sqlx::query!(
        "SELECT state, rows_done FROM request_log_erasures WHERE id = $1",
        to_uuid(request)
    )
    .fetch_one(&r.pool)
    .await
    .unwrap();
    assert_eq!((state.state.as_str(), state.rows_done), ("done", 3));
    let untouched = sqlx::query_scalar!(
        r#"SELECT user_id IS NOT NULL AS "named!" FROM request_logs WHERE request_id = $1"#,
        other
    )
    .fetch_one(&r.pool)
    .await
    .unwrap();
    assert!(untouched, "another organization's row keeps its user");
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'request_logs.erasure_done'"#
    )
    .fetch_one(&r.pool)
    .await
    .unwrap();
    assert_eq!(audited, 1);
}

#[tokio::test]
async fn jobs_are_fenced_by_leader_epoch() {
    let r = rig("rl_jobs_fence").await;
    let job = RequestLogShortRetention {
        repo: PgRequestLogMaintenance::new(&r.pools),
        clock: Now,
        retention: RequestLogRetention::default(),
    };
    let stale = lease(&r, &job).await;
    // A newer election bumps the epoch; the stale lease must not delete anything.
    r.lock.release(&stale).await.unwrap();
    let _current = lease(&r, &job).await;
    let short = org(&r.pool, "short-fenced", Some(0)).await;
    log_row(&r.pool, Some(short), None, 3, false).await;
    let error = job.run_once(&stale).await.unwrap_err();
    assert!(
        matches!(error, litellm_ports::jobs::JobError::Fenced { .. }),
        "{error:?}"
    );
    assert_eq!(count(&r.pool, short).await, 1);
}

#[tokio::test]
async fn erasure_nulls_the_key_of_a_key_the_subject_owns_and_keeps_other_keys() {
    let r = rig("rl_jobs_erasure_keys").await;
    let a = org(&r.pool, "a", None).await;
    let team = Ulid::new();
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 't')",
        to_uuid(team),
        to_uuid(a.ulid())
    )
    .execute(&r.pool)
    .await
    .unwrap();
    let (subject, colleague) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    for (user, mail) in [(subject, "s@example.test"), (colleague, "c@example.test")] {
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, $2)",
            to_uuid(user.ulid()),
            mail
        )
        .execute(&r.pool)
        .await
        .unwrap();
    }
    let key_of = |owner: UserId, prefix: &'static str| {
        let pool = r.pool.clone();
        async move {
            let id = Ulid::new();
            sqlx::query!(
                "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id, scopes, name, key_hash, key_prefix, issued_at) \
                 VALUES ($1::uuid, $1::uuid, $2, $3, 'active', $4, '{inference}', 'k', sha256(convert_to($1::uuid::text, 'UTF8')), $5, now())",
                uuid::Uuid::from_u128(id.0),
                to_uuid(a.ulid()),
                to_uuid(team),
                to_uuid(owner.ulid()),
                prefix
            )
            .execute(&pool)
            .await
            .unwrap();
            id
        }
    };
    let (own_key, other_key) = (
        key_of(subject, "ownkey00").await,
        key_of(colleague, "othkey00").await,
    );
    // One row names the subject only through the key it owns (a service call under that key),
    // one belongs to the colleague and the colleague's key.
    let through_key = log_row(&r.pool, Some(a), None, 0, false).await;
    let colleague_row = log_row(&r.pool, Some(a), Some(colleague), 0, false).await;
    for (id, key) in [(&through_key, own_key), (&colleague_row, other_key)] {
        sqlx::query!(
            "UPDATE request_logs SET key_id = $2 WHERE request_id = $1",
            id,
            uuid::Uuid::from_u128(key.0)
        )
        .execute(&r.pool)
        .await
        .unwrap();
    }
    let request = Ulid::new();
    sqlx::query!(
        "INSERT INTO request_log_erasures (id, requested_by, org_id, user_id, state) VALUES ($1, 'tester', $2, $3, 'pending')",
        to_uuid(request),
        to_uuid(a.ulid()),
        to_uuid(subject.ulid())
    )
    .execute(&r.pool)
    .await
    .unwrap();
    let job = RequestLogErasure {
        repo: PgRequestLogMaintenance::new(&r.pools),
        ids: UlidGen,
    };
    let lease = lease(&r, &job).await;
    job.run_once(&lease).await.unwrap();
    job.run_once(&lease).await.unwrap();
    let key_of_row = |id: String| {
        let pool = r.pool.clone();
        async move {
            sqlx::query_scalar!(
                r#"SELECT key_id FROM request_logs WHERE request_id = $1"#,
                id
            )
            .fetch_one(&pool)
            .await
            .unwrap()
        }
    };
    assert_eq!(
        key_of_row(through_key).await,
        None,
        "the subject's own key is gone from the row"
    );
    assert_eq!(
        key_of_row(colleague_row).await,
        Some(uuid::Uuid::from_u128(other_key.0)),
        "another user's key is untouched"
    );
}
