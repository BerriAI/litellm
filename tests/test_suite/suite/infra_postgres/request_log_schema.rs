//! Request log, rollup and health check tables (plan P10 Task 2, design §8.26.2, §8.26.6): the
//! partitioning, the constraints and the indexes the list filters rely on.
// The statements here are the case under test: DDL, partition probes and EXPLAINs built from the
// window or the filter being checked. They cannot be compile-time-checked macros.
#![allow(clippy::disallowed_methods)]

use litellm_test_suite::pg::{TestDb, sqlstate};
use sqlx::{Executor, PgPool};

async fn state_of(pool: &PgPool, sql: &str) -> Option<String> {
    match pool.execute(sql).await {
        Ok(_) => None,
        Err(e) => Some(sqlstate(e).unwrap_or_default()),
    }
}

fn log_row(request_id: &str, started_at: &str, extra_columns: &str, extra_values: &str) -> String {
    format!(
        "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome{extra_columns}) \
         VALUES ('{request_id}', '{started_at}', 'inference', 'chat', 'success'{extra_values})"
    )
}

#[tokio::test]
async fn partitioned_tables_are_range_partitioned_with_default_partition() {
    let db = TestDb::fresh("request_log_partitioned").unwrap();
    let pool = db.pool().await.unwrap();
    let tables = [
        "request_logs",
        "request_log_bodies",
        "request_rollups",
        "tool_call_rollups",
        "deployment_health_checks",
    ];
    for table in tables {
        let strategy = sqlx::query_scalar::<_, String>(
            "SELECT pt.partstrat::text FROM pg_partitioned_table pt WHERE pt.partrelid = $1::text::regclass",
        )
        .bind(table)
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(strategy, "r", "{table} is range partitioned");
        let default_partitions = sqlx::query_scalar::<_, i64>(
            "SELECT count(*) FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid \
              WHERE i.inhparent = $1::text::regclass AND c.relname = $2",
        )
        .bind(table)
        .bind(format!("{table}_default"))
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(default_partitions, 1, "{table} has a DEFAULT partition");
    }
}

#[tokio::test]
async fn ensure_partitions_creates_seven_daily_partitions_for_request_logs_and_bodies() {
    let db = TestDb::fresh("request_log_ensure").unwrap();
    let pool = db.pool().await.unwrap();
    for table in ["request_logs", "request_log_bodies"] {
        let created = sqlx::query_scalar::<_, i32>(
            "SELECT litellm_ensure_partitions($1::text::regclass, 'day', 7)",
        )
        .bind(table)
        .fetch_one(&pool)
        .await
        .unwrap();
        // Today and the seven days ahead.
        assert_eq!(created, 8, "{table}");
        let names = sqlx::query_scalar::<_, String>(
            "SELECT c.relname::text FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid \
              WHERE i.inhparent = $1::text::regclass AND c.relname::text ~ ('^' || $1 || '_p[0-9]{8}$')",
        )
        .bind(table)
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(names.len(), 8, "{table}: {names:?}");
    }
}

#[tokio::test]
async fn rollup_unique_key_treats_nulls_as_equal() {
    let db = TestDb::fresh("request_log_rollup_unique").unwrap();
    let pool = db.pool().await.unwrap();
    let insert = "INSERT INTO request_rollups (day, requests) VALUES ('2026-12-01', 1)";
    assert_eq!(state_of(&pool, insert).await, None);
    assert_eq!(state_of(&pool, insert).await.as_deref(), Some("23505"));
    let tools = "INSERT INTO tool_call_rollups (day, calls) VALUES ('2026-12-01', 1)";
    assert_eq!(state_of(&pool, tools).await, None);
    assert_eq!(state_of(&pool, tools).await.as_deref(), Some("23505"));
}

#[tokio::test]
async fn auth_failure_row_with_tenant_columns_is_rejected() {
    let db = TestDb::fresh("request_log_auth_failure").unwrap();
    let pool = db.pool().await.unwrap();
    let rejected = |columns: &str, values: &str| {
        format!(
            "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome{columns}) \
             VALUES (gen_random_uuid()::text, now(), 'inference', 'chat', 'rejected_auth'{values})"
        )
    };
    assert_eq!(state_of(&pool, &rejected("", "")).await, None);
    assert_eq!(
        state_of(&pool, &rejected(", key_prefix", ", 'abcd1234'")).await,
        None
    );
    assert_eq!(
        state_of(&pool, &rejected(", key_prefix", ", 'abcd12345678'"))
            .await
            .as_deref(),
        Some("23514"),
        "only the 8 character prefix may be stored"
    );
    for column in ["org_id", "team_id", "user_id", "key_id"] {
        assert_eq!(
            state_of(
                &pool,
                &rejected(&format!(", {column}"), ", gen_random_uuid()")
            )
            .await
            .as_deref(),
            Some("23514"),
            "{column} is empty on an authentication failure"
        );
    }
}

#[tokio::test]
async fn sample_weight_error_message_and_user_agent_limits_hold() {
    let db = TestDb::fresh("request_log_limits").unwrap();
    let pool = db.pool().await.unwrap();
    assert_eq!(
        state_of(
            &pool,
            &log_row("r1", "2026-12-01T00:00:00Z", ", sample_weight", ", 0")
        )
        .await
        .as_deref(),
        Some("23514")
    );
    let long_message = "x".repeat(2049);
    assert_eq!(
        state_of(
            &pool,
            &log_row(
                "r2",
                "2026-12-01T00:00:00Z",
                ", error_message",
                &format!(", '{long_message}'")
            )
        )
        .await
        .as_deref(),
        Some("23514")
    );
    let fitting = "x".repeat(2048);
    assert_eq!(
        state_of(
            &pool,
            &log_row(
                "r3",
                "2026-12-01T00:00:00Z",
                ", error_message",
                &format!(", '{fitting}'")
            )
        )
        .await,
        None
    );
    let long_agent = "a".repeat(257);
    assert_eq!(
        state_of(
            &pool,
            &log_row(
                "r4",
                "2026-12-01T00:00:00Z",
                ", user_agent",
                &format!(", '{long_agent}'")
            )
        )
        .await
        .as_deref(),
        Some("23514")
    );
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome) \
             VALUES ('r5', now(), 'inference', 'chat', 'weird')"
        )
        .await
        .as_deref(),
        Some("23514"),
        "outcome is one of the ten domain values"
    );
}

#[tokio::test]
async fn erasure_request_needs_exactly_one_subject() {
    let db = TestDb::fresh("request_log_erasure").unwrap();
    let pool = db.pool().await.unwrap();
    pool.execute("INSERT INTO users (id, email) VALUES (gen_random_uuid(), 'e@example.test')")
        .await
        .unwrap();
    let user = sqlx::query_scalar::<_, uuid::Uuid>("SELECT id FROM users LIMIT 1")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO request_log_erasures (id, requested_by, state) VALUES (gen_random_uuid(), 'u', 'pending')"
        )
        .await
        .as_deref(),
        Some("23514"),
        "no subject"
    );
    assert_eq!(
        state_of(
            &pool,
            &format!(
                "INSERT INTO request_log_erasures (id, requested_by, user_id, state) \
                 VALUES (gen_random_uuid(), 'u', '{user}', 'pending')"
            )
        )
        .await,
        None
    );
}

#[tokio::test]
async fn trace_tag_tool_and_prefix_filters_use_an_index() {
    let db = TestDb::fresh("request_log_filters").unwrap();
    let pool = db.pool().await.unwrap();
    pool.execute(
        "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, trace_id, tool_name, mcp_server_id, tags) \
         SELECT 'req_' || lpad(n::text, 8, '0'), now() - (n || ' seconds')::interval, 'inference', 'chat', 'success', \
                'trace' || n, 'tool' || (n % 50), gen_random_uuid(), ARRAY['tag' || (n % 40)] \
           FROM generate_series(1, 4000) AS n",
    )
    .await
    .unwrap();
    pool.execute("ANALYZE request_logs").await.unwrap();
    // No time bound on purpose: the primary key could serve one, and the filter's own index is what
    // is under test. With sequential scans disabled the filter is index-backed or the plan has a
    // Seq Scan node.
    let filters = [
        ("trace_id = 'trace7'", "trace"),
        ("tool_name = 'tool3'", "tool"),
        ("tags @> ARRAY['tag5']", "tag"),
        ("request_id LIKE 'req\\_000039%'", "prefix"),
    ];
    for (predicate, label) in filters {
        let mut tx = pool.begin().await.unwrap();
        tx.execute("SET LOCAL enable_seqscan = off").await.unwrap();
        let plan = sqlx::query_scalar::<_, String>(&format!(
            "EXPLAIN SELECT request_id FROM request_logs WHERE {predicate}"
        ))
        .fetch_all(&mut *tx)
        .await
        .unwrap()
        .join("\n");
        tx.rollback().await.unwrap();
        assert!(
            !plan.contains("Seq Scan") && (plan.contains("Index") || plan.contains("Bitmap")),
            "{label} filter must be index-backed:\n{plan}"
        );
    }
}

#[tokio::test]
async fn list_query_prunes_to_requested_days() {
    let db = TestDb::fresh("request_log_pruning").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query_scalar::<_, i32>("SELECT litellm_ensure_partitions('request_logs', 'day', 7)")
        .fetch_one(&pool)
        .await
        .unwrap();
    pool.execute(
        "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome) \
         SELECT 'req_' || d, date_trunc('day', now() AT TIME ZONE 'UTC') + (d || ' days')::interval + interval '1 hour', \
                'inference', 'chat', 'success' \
           FROM generate_series(0, 7) AS d",
    )
    .await
    .unwrap();
    // The bounds come from now(), so pruning happens at executor start: the executed plan lists the
    // pruned partitions as "never executed" or omits them.
    let analyzed = sqlx::query_scalar::<_, String>(
        "EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) SELECT request_id FROM request_logs \
          WHERE started_at >= date_trunc('day', now() AT TIME ZONE 'UTC') + interval '2 days' \
            AND started_at < date_trunc('day', now() AT TIME ZONE 'UTC') + interval '3 days'",
    )
    .fetch_all(&pool)
    .await
    .unwrap()
    .join("\n");
    let scanned: Vec<&str> = analyzed
        .lines()
        .filter(|l| l.contains("request_logs_p") && !l.contains("never executed"))
        .collect();
    assert_eq!(
        scanned.len(),
        1,
        "only the requested day is scanned, the rest are pruned:\n{analyzed}"
    );
}

async fn plan_of(pool: &PgPool, from: &str, to: &str, filter: &str) -> String {
    let sql = format!(
        "EXPLAIN (COSTS OFF) SELECT request_id FROM request_logs \
          WHERE started_at >= '{from} 00:00:00+00'::timestamptz AND started_at < '{to} 00:00:00+00'::timestamptz{filter}"
    );
    sqlx::query_scalar::<_, String>(&sql)
        .fetch_all(pool)
        .await
        .unwrap()
        .join("\n")
}

async fn day_offset(pool: &PgPool, days: i32) -> (String, String) {
    sqlx::query_as::<_, (String, String)>(
        "SELECT to_char(d, 'YYYY-MM-DD'), to_char(d, 'YYYYMMDD') FROM (SELECT (now() AT TIME ZONE 'UTC')::date + $1 AS d) s",
    )
    .bind(days)
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn a_day_window_and_a_single_request_lookup_touch_only_the_partitions_of_their_days() {
    let db = TestDb::fresh("request_log_pruning").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query("SELECT litellm_ensure_partitions('request_logs'::regclass, 'day', 7)")
        .execute(&pool)
        .await
        .unwrap();
    let ((today, today_name), (tomorrow, tomorrow_name), (after, after_name)) = (
        day_offset(&pool, 0).await,
        day_offset(&pool, 1).await,
        day_offset(&pool, 2).await,
    );
    // The list of one day reads that day's partition and no other.
    let one_day = plan_of(&pool, &today, &tomorrow, "").await;
    assert!(
        one_day.contains(&format!("request_logs_p{today_name}")),
        "{one_day}"
    );
    for other in [&tomorrow_name, &after_name] {
        assert!(
            !one_day.contains(&format!("request_logs_p{other}")),
            "{one_day}"
        );
    }
    assert!(
        !one_day.contains("request_logs_default"),
        "the default partition is pruned: {one_day}"
    );
    // A lookup by request id reads the day before and after the id's day: the ULID gives the day.
    let around = plan_of(&pool, &today, &after, " AND request_id = 'req_x'").await;
    assert!(
        around.contains(&format!("request_logs_p{today_name}")),
        "{around}"
    );
    assert!(
        around.contains(&format!("request_logs_p{tomorrow_name}")),
        "{around}"
    );
    assert!(
        !around.contains(&format!("request_logs_p{after_name}")),
        "{around}"
    );
}
