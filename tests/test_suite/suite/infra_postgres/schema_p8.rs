use std::collections::{BTreeMap, BTreeSet};

use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::pg::{TestDb, sqlstate};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

const CHECK_VIOLATION: &str = "23514";
const UNIQUE_VIOLATION: &str = "23505";

const NEW_TABLES: &[(&str, &[&str])] = &[
    (
        "event_log",
        &[
            "seq",
            "event_day",
            "event_id",
            "kind",
            "org_id",
            "team_id",
            "key_id",
            "metadata",
            "payload_ref",
            "sequenced_at",
            "enqueued_at",
        ],
    ),
    (
        "event_log_watermark",
        &["singleton", "high", "leader_epoch"],
    ),
    ("event_dedup", &["dedup_key", "first_seq", "expires_at"]),
    (
        "event_payloads",
        &[
            "payload_ref",
            "event_day",
            "team_id",
            "sealed",
            "redaction_version",
            "expires_at",
        ],
    ),
    (
        "integrations",
        &[
            "id",
            "scope",
            "org_id",
            "team_id",
            "key_id",
            "kind",
            "name",
            "config",
            "credential_id",
            "event_kinds",
            "status",
            "suppress_inherited",
            "content",
            "version",
            "created_by",
            "created_at",
            "updated_at",
        ],
    ),
    (
        "integration_cursors",
        &[
            "integration_id",
            "cursor_seq",
            "state",
            "lease_owner",
            "lease_epoch",
            "lease_until",
            "consecutive_failures",
            "next_attempt_at",
            "breaker_state",
            "breaker_window_start",
            "breaker_window_total",
            "breaker_window_failed",
            "last_error",
        ],
    ),
    (
        "integration_dlq",
        &[
            "integration_id",
            "seq",
            "event_id",
            "event",
            "reason",
            "attempts",
            "failed_at",
        ],
    ),
    (
        "integration_gaps",
        &[
            "integration_id",
            "from_seq",
            "to_seq",
            "reason",
            "recorded_at",
        ],
    ),
    (
        "export_runs",
        &[
            "integration_id",
            "window_start",
            "window_end",
            "status",
            "row_count",
            "started_at",
            "finished_at",
        ],
    ),
    (
        "plugins",
        &[
            "id",
            "owner_org",
            "kind",
            "enabled",
            "position",
            "params",
            "credential_id",
            "created_at",
            "updated_at",
            "version",
        ],
    ),
    (
        "plugin_consents",
        &[
            "org_id",
            "target_kind",
            "target_id",
            "data_categories",
            "consented_at",
            "consented_by",
        ],
    ),
    (
        "guardrail_configs",
        &[
            "id",
            "name",
            "driver",
            "group_name",
            "modes",
            "params",
            "credential_id",
            "default_on",
            "enforced",
            "priority",
            "weight",
            "run_in_parallel",
            "scan_raw_request",
            "stream_policy",
            "on_unreachable",
            "on_error",
            "timeout_ms",
            "num_retries",
            "price_override",
            "in_spend",
            "logging_only",
            "owner_org",
            "submitted_by_team",
            "status",
            "version",
        ],
    ),
    (
        "guardrail_mounts",
        &["scope_kind", "scope_id", "guardrail_id"],
    ),
    (
        "guardrail_results",
        &[
            "created_at",
            "request_id",
            "guardrail_id",
            "mode",
            "status",
            "duration_ms",
            "cost",
            "units",
            "sources",
            "org_id",
            "team_id",
        ],
    ),
    (
        "guardrail_rollups",
        &[
            "day",
            "subject_kind",
            "subject_id",
            "org_id",
            "team_id",
            "decision",
            "count",
            "duration_ms_sum",
            "score_sum",
        ],
    ),
    (
        "content_filter_lists",
        &["id", "owner_org", "kind", "name", "content", "sha256"],
    ),
    (
        "alert_channels",
        &[
            "id",
            "kind",
            "owner_org",
            "config",
            "credential_id",
            "status",
        ],
    ),
    (
        "alert_routes",
        &[
            "id",
            "alert_type",
            "scope_type",
            "scope_id",
            "min_level",
            "channel_id",
            "filter_cel",
            "digest_interval_s",
            "enabled",
        ],
    ),
    (
        "alert_state",
        &[
            "alert_type",
            "dedup_key",
            "first_sent_at",
            "last_sent_at",
            "count",
        ],
    ),
    (
        "alert_silences",
        &[
            "id",
            "matcher",
            "starts_at",
            "ends_at",
            "created_by",
            "reason",
        ],
    ),
    (
        "alert_deliveries",
        &[
            "id",
            "alert_type",
            "dedup_key",
            "channel_id",
            "recipient_sha256",
            "template",
            "result",
            "attempted_at",
        ],
    ),
    (
        "alert_detector_state",
        &["detector", "high_water", "updated_at"],
    ),
    (
        "email_event_settings",
        &["org_id", "event", "enabled", "template"],
    ),
    ("alert_recipients", &["scope_kind", "scope_id", "email"]),
    (
        "spend_capture_checks",
        &["day", "provider", "captured", "billed", "ratio"],
    ),
    (
        "key_storage_targets",
        &[
            "id",
            "name",
            "backend",
            "settings",
            "endpoint",
            "credential_id",
            "path_template",
            "enabled",
            "created_at",
            "updated_at",
            "version",
        ],
    ),
    (
        "key_storage_orgs",
        &["org_id", "target_id", "enabled_by", "enabled_at"],
    ),
];

const ADDED_COLUMNS: &[(&str, &str)] = &[
    ("billing_operations", "captured_model"),
    ("billing_operations", "realtime"),
    ("organizations", "logging_policy"),
    ("teams", "logging_policy"),
    ("api_keys", "logging_policy"),
    ("teams", "allow_request_modification"),
    ("teams", "disable_global_guardrails"),
    ("teams", "opted_out_global_guardrails"),
    ("api_keys", "disable_global_guardrails"),
];

fn new_id() -> Uuid {
    to_uuid(Ulid::new())
}

async fn tenant(pool: &PgPool) -> FixtureIds {
    TenantFixture::insert_org_team_key(pool).await.unwrap()
}

async fn violation(result: Result<sqlx::postgres::PgQueryResult, sqlx::Error>) -> String {
    sqlstate(result.unwrap_err()).unwrap()
}

async fn insert_event_log(
    pool: &PgPool,
    day: &str,
    seq: i64,
) -> Result<sqlx::postgres::PgQueryResult, sqlx::Error> {
    sqlx::query!(
        "INSERT INTO event_log (seq, event_day, event_id, kind, metadata)
         VALUES ($1, $2::text::date, $3, 'usage', '{}')",
        seq,
        day,
        new_id()
    )
    .execute(pool)
    .await
}

async fn insert_integration(
    pool: &PgPool,
    scope: &str,
    org: Option<Uuid>,
    team: Option<Uuid>,
    key: Option<Uuid>,
    name: &str,
    status: &str,
) -> Result<sqlx::postgres::PgQueryResult, sqlx::Error> {
    sqlx::query!(
        "INSERT INTO integrations (id, scope, org_id, team_id, key_id, kind, name, status, created_by)
         VALUES ($1, $2, $3, $4, $5, 'generic_api', $6, $7, 'test')",
        new_id(),
        scope,
        org,
        team,
        key,
        name,
        status
    )
    .execute(pool)
    .await
}

async fn insert_mount(
    pool: &PgPool,
    kind: &str,
    scope: Uuid,
    guardrail: Uuid,
) -> Result<sqlx::postgres::PgQueryResult, sqlx::Error> {
    sqlx::query!(
        "INSERT INTO guardrail_mounts (scope_kind, scope_id, guardrail_id) VALUES ($1, $2, $3)",
        kind,
        scope,
        guardrail
    )
    .execute(pool)
    .await
}

async fn insert_guardrail_result(
    pool: &PgPool,
    org: Uuid,
    status: &str,
) -> Result<sqlx::postgres::PgQueryResult, sqlx::Error> {
    sqlx::query!(
        "INSERT INTO guardrail_results (request_id, guardrail_id, mode, status, duration_ms, org_id)
         VALUES ($1, $2, 'pre_call', $3, 5, $4)",
        new_id(),
        new_id(),
        status,
        org
    )
    .execute(pool)
    .await
}

async fn insert_outbox(
    pool: &PgPool,
    kind: &str,
) -> Result<sqlx::postgres::PgQueryResult, sqlx::Error> {
    sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, metadata) VALUES ($1, $2, '{}')",
        new_id(),
        kind
    )
    .execute(pool)
    .await
}

#[tokio::test]
async fn p8_tables_exist_with_design_columns() {
    let db = TestDb::fresh("p8_schema_columns").unwrap();
    let pool = db.pool().await.unwrap();
    let rows = sqlx::query!(
        r#"SELECT table_name::text AS "table_name!", column_name::text AS "column_name!"
           FROM information_schema.columns WHERE table_schema = current_schema()"#
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    let mut actual: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for row in rows {
        actual
            .entry(row.table_name)
            .or_default()
            .insert(row.column_name);
    }
    for (table, columns) in NEW_TABLES {
        let expected: BTreeSet<String> = columns.iter().map(|c| (*c).to_owned()).collect();
        assert_eq!(actual.get(*table), Some(&expected), "table {table}");
    }
    for (table, column) in ADDED_COLUMNS {
        assert!(
            actual
                .get(*table)
                .is_some_and(|cols| cols.contains(*column)),
            "column {table}.{column}"
        );
    }
}

#[tokio::test]
async fn event_log_primary_key_rejects_duplicate_day_and_seq() {
    let db = TestDb::fresh("p8_schema_event_log_pk").unwrap();
    let pool = db.pool().await.unwrap();
    insert_event_log(&pool, "2026-01-01", 1).await.unwrap();
    insert_event_log(&pool, "2026-01-01", 2).await.unwrap();
    assert_eq!(
        violation(insert_event_log(&pool, "2026-01-01", 1).await).await,
        UNIQUE_VIOLATION
    );
}

#[tokio::test]
async fn event_log_watermark_holds_exactly_one_row() {
    let db = TestDb::fresh("p8_schema_watermark").unwrap();
    let pool = db.pool().await.unwrap();
    let row = sqlx::query!("SELECT high, leader_epoch FROM event_log_watermark")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!((row.high, row.leader_epoch), (0, 0));
    for singleton in [true, false] {
        let err = sqlx::query!(
            "INSERT INTO event_log_watermark (singleton, high, leader_epoch) VALUES ($1, 0, 0)",
            singleton
        )
        .execute(&pool)
        .await;
        let expected = if singleton {
            UNIQUE_VIOLATION
        } else {
            CHECK_VIOLATION
        };
        assert_eq!(violation(err).await, expected, "singleton={singleton}");
    }
}

#[tokio::test]
async fn integrations_scope_must_match_its_id_columns() {
    let db = TestDb::fresh("p8_schema_integration_scope").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let (org, team, key) = (to_uuid(t.org), to_uuid(t.team), to_uuid(t.key));

    insert_integration(&pool, "global", None, None, None, "g", "active")
        .await
        .unwrap();
    insert_integration(&pool, "org", Some(org), None, None, "o", "active")
        .await
        .unwrap();
    insert_integration(&pool, "team", Some(org), Some(team), None, "t", "paused")
        .await
        .unwrap();
    insert_integration(
        &pool,
        "key",
        Some(org),
        Some(team),
        Some(key),
        "k",
        "active",
    )
    .await
    .unwrap();

    let bad = [
        ("org", None, None, None),
        ("global", Some(org), None, None),
        ("team", Some(org), None, None),
        ("key", Some(org), Some(team), None),
        ("org", Some(org), Some(team), None),
    ];
    for (i, (scope, o, tm, k)) in bad.into_iter().enumerate() {
        let result = insert_integration(&pool, scope, o, tm, k, &format!("bad{i}"), "active").await;
        assert_eq!(violation(result).await, CHECK_VIOLATION, "{scope} case {i}");
    }
}

#[tokio::test]
async fn integration_status_is_only_the_admin_intent() {
    let db = TestDb::fresh("p8_schema_integration_status").unwrap();
    let pool = db.pool().await.unwrap();
    for status in ["stalled", "misconfigured", "deferred_unlicensed", "x"] {
        let result = insert_integration(&pool, "global", None, None, None, status, status).await;
        assert_eq!(violation(result).await, CHECK_VIOLATION, "{status}");
    }
}

#[tokio::test]
async fn integration_names_are_unique_per_org_and_among_globals() {
    let db = TestDb::fresh("p8_schema_integration_names").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let org = to_uuid(t.org);
    insert_integration(&pool, "global", None, None, None, "dup", "active")
        .await
        .unwrap();
    insert_integration(&pool, "org", Some(org), None, None, "dup", "active")
        .await
        .unwrap();
    let global = insert_integration(&pool, "global", None, None, None, "dup", "active").await;
    assert_eq!(violation(global).await, UNIQUE_VIOLATION);
    let scoped = insert_integration(&pool, "org", Some(org), None, None, "dup", "active").await;
    assert_eq!(violation(scoped).await, UNIQUE_VIOLATION);
}

#[tokio::test]
async fn cursor_state_and_breaker_state_are_closed_sets() {
    let db = TestDb::fresh("p8_schema_cursor_states").unwrap();
    let pool = db.pool().await.unwrap();
    insert_integration(&pool, "global", None, None, None, "c", "active")
        .await
        .unwrap();
    let id = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM integrations"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    for state in ["active", "stalled", "misconfigured", "deferred_unlicensed"] {
        sqlx::query!(
            "INSERT INTO integration_cursors (integration_id, state) VALUES ($1, $2)
             ON CONFLICT (integration_id) DO UPDATE SET state = EXCLUDED.state",
            id,
            state
        )
        .execute(&pool)
        .await
        .unwrap();
    }
    let bad_state = sqlx::query!(
        "UPDATE integration_cursors SET state = 'paused' WHERE integration_id = $1",
        id
    )
    .execute(&pool)
    .await;
    assert_eq!(violation(bad_state).await, CHECK_VIOLATION);
    for breaker in ["closed", "open", "half_open"] {
        sqlx::query!(
            "UPDATE integration_cursors SET breaker_state = $2 WHERE integration_id = $1",
            id,
            breaker
        )
        .execute(&pool)
        .await
        .unwrap();
    }
    let bad_breaker = sqlx::query!(
        "UPDATE integration_cursors SET breaker_state = 'broken' WHERE integration_id = $1",
        id
    )
    .execute(&pool)
    .await;
    assert_eq!(violation(bad_breaker).await, CHECK_VIOLATION);
}

#[tokio::test]
async fn integration_gap_reasons_are_closed() {
    let db = TestDb::fresh("p8_schema_gap_reason").unwrap();
    let pool = db.pool().await.unwrap();
    insert_integration(&pool, "global", None, None, None, "g", "active")
        .await
        .unwrap();
    let id = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM integrations"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    for (from, reason) in [(1_i64, "retention"), (10, "deferred_evicted")] {
        sqlx::query!(
            "INSERT INTO integration_gaps (integration_id, from_seq, to_seq, reason) VALUES ($1, $2::bigint, $2::bigint + 5, $3)",
            id,
            from,
            reason
        )
        .execute(&pool)
        .await
        .unwrap();
    }
    let bad = sqlx::query!(
        "INSERT INTO integration_gaps (integration_id, from_seq, to_seq, reason) VALUES ($1, 20, 25, 'lost')",
        id
    )
    .execute(&pool)
    .await;
    assert_eq!(violation(bad).await, CHECK_VIOLATION);
}

#[tokio::test]
async fn guardrail_mounts_reject_the_same_triple_twice() {
    let db = TestDb::fresh("p8_schema_guardrail_mounts").unwrap();
    let pool = db.pool().await.unwrap();
    let guardrail = new_id();
    sqlx::query!(
        "INSERT INTO guardrail_configs (id, name, driver, modes) VALUES ($1, 'g', 'regex', '{pre_call}')",
        guardrail
    )
    .execute(&pool)
    .await
    .unwrap();
    let scope = new_id();
    insert_mount(&pool, "org", scope, guardrail).await.unwrap();
    insert_mount(&pool, "deployment", scope, guardrail)
        .await
        .unwrap();
    let again = insert_mount(&pool, "org", scope, guardrail).await;
    assert_eq!(violation(again).await, UNIQUE_VIOLATION);
    let unknown = insert_mount(&pool, "planet", scope, guardrail).await;
    assert_eq!(violation(unknown).await, CHECK_VIOLATION);
}

#[tokio::test]
async fn guardrail_results_status_has_six_values() {
    let db = TestDb::fresh("p8_schema_guardrail_results").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let org = to_uuid(t.org);
    for status in [
        "success",
        "flagged",
        "intervened",
        "failed_open",
        "failed_closed",
        "not_run",
    ] {
        insert_guardrail_result(&pool, org, status).await.unwrap();
    }
    let unknown = insert_guardrail_result(&pool, org, "blocked").await;
    assert_eq!(violation(unknown).await, CHECK_VIOLATION);
}

#[tokio::test]
async fn event_outbox_accepts_the_p8_kinds_and_rejects_unknown_ones() {
    let db = TestDb::fresh("p8_schema_outbox_kinds").unwrap();
    let pool = db.pool().await.unwrap();
    for kind in ["guardrail_verdict", "alert", "mcp", "usage"] {
        insert_outbox(&pool, kind).await.unwrap();
    }
    assert_eq!(
        violation(insert_outbox(&pool, "x").await).await,
        CHECK_VIOLATION
    );
}

#[tokio::test]
async fn billing_operations_captured_model_is_nullable() {
    let db = TestDb::fresh("p8_schema_captured_model").unwrap();
    let pool = db.pool().await.unwrap();
    let nullable = sqlx::query_scalar!(
        r#"SELECT (is_nullable::text = 'YES') AS "nullable!" FROM information_schema.columns
           WHERE table_schema = current_schema() AND table_name = 'billing_operations'
             AND column_name = 'captured_model'"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(nullable);
}

async fn day_partitions(pool: &PgPool, parent: &str) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT c.relname::text AS "name!"
           FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
           WHERE inh.inhparent = $1::text::regclass ORDER BY 1"#,
        parent
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn day_partition_functions_manage_event_log_and_payloads() {
    let db = TestDb::fresh("p8_schema_day_partitions").unwrap();
    let pool = db.pool().await.unwrap();
    for parent in ["event_log", "event_payloads"] {
        let default = format!("{parent}_default");
        assert_eq!(
            day_partitions(&pool, parent).await,
            std::slice::from_ref(&default)
        );

        let created = sqlx::query_scalar!(
            "SELECT litellm_ensure_partitions($1::text::regclass, 'day', 3)",
            parent
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(created, Some(4), "{parent}");
        let again = sqlx::query_scalar!(
            "SELECT litellm_ensure_partitions($1::text::regclass, 'day', 3)",
            parent
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(again, Some(0), "{parent} is idempotent");
        let names = day_partitions(&pool, parent).await;
        assert_eq!(names.len(), 5);
        assert!(names.contains(&default));

        let dropped = sqlx::query_scalar!(
            "SELECT litellm_drop_partitions_before($1::text::regclass,
                    (date_trunc('day', now() AT TIME ZONE 'UTC') + interval '2 days') AT TIME ZONE 'UTC')",
            parent
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(dropped, Some(2), "{parent}");
        let left = day_partitions(&pool, parent).await;
        assert_eq!(
            left.len(),
            3,
            "{parent}: two newer days and the default remain"
        );
        assert!(left.contains(&default));
    }
}

#[tokio::test]
async fn guardrail_flags_default_to_the_closed_values() {
    let db = TestDb::fresh("p8_schema_guardrail_flags").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let team = sqlx::query!(
        r#"SELECT allow_request_modification, disable_global_guardrails,
                  cardinality(opted_out_global_guardrails) AS "opted_out!"
             FROM teams WHERE id = $1"#,
        to_uuid(t.team)
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(!team.allow_request_modification);
    assert!(!team.disable_global_guardrails);
    assert_eq!(team.opted_out, 0);
    let key = sqlx::query_scalar!(
        "SELECT disable_global_guardrails FROM api_keys WHERE id = $1",
        to_uuid(t.key)
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(!key);
}

#[tokio::test]
async fn guardrail_results_sources_are_a_closed_set_of_mount_sources() {
    let db = TestDb::fresh("p8_schema_guardrail_sources").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let org = to_uuid(t.org);
    let insert = |sources: Vec<String>| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO guardrail_results (request_id, guardrail_id, mode, status, duration_ms, org_id, sources, units)
                 VALUES ($1, $2, 'pre_call', 'success', 5, $3, $4, '{\"contentPolicyUnits\": 2}')",
                new_id(),
                new_id(),
                org,
                &sources
            )
            .execute(&pool)
            .await
        }
    };
    for source in litellm_domain::guardrails::mounts::MountSource::ALL {
        insert(vec![source.as_str().to_owned()]).await.unwrap();
    }
    insert(vec!["enforced".to_owned(), "team".to_owned()])
        .await
        .unwrap();
    assert_eq!(
        violation(insert(vec!["somebody".to_owned()]).await).await,
        CHECK_VIOLATION
    );
}

#[tokio::test]
async fn key_storage_targets_name_a_writable_backend_consistently_and_orgs_pick_one() {
    let db = TestDb::fresh("p8_schema_key_storage").unwrap();
    let pool = db.pool().await.unwrap();
    let ids = tenant(&pool).await;
    let credential = new_id();
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, NULL, 'ks', 'integration_secret', '\\x00'::bytea, '\\x00'::bytea, 'kek')",
        credential
    )
    .execute(&pool)
    .await
    .unwrap();
    let insert = |id: Uuid,
                  name: &'static str,
                  backend: &'static str,
                  settings: serde_json::Value| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO key_storage_targets (id, name, backend, settings, endpoint, credential_id, path_template)
                 VALUES ($1, $2, $3, $4, 'https://vault.example.test/', $5, 'keys/{key_id}')",
                id,
                name,
                backend,
                settings,
                credential
            )
            .execute(&pool)
            .await
        }
    };
    let first = new_id();
    insert(first, "a", "vault", serde_json::json!({"backend": "vault"}))
        .await
        .unwrap();
    for (name, backend) in [("b", "env"), ("c", "aws_kms"), ("d", "cyberark")] {
        let bad = insert(
            new_id(),
            name,
            backend,
            serde_json::json!({"backend": backend}),
        )
        .await;
        assert_eq!(violation(bad).await, CHECK_VIOLATION, "{backend}");
    }
    let mismatch = insert(
        new_id(),
        "e",
        "vault",
        serde_json::json!({"backend": "gcp_sm"}),
    )
    .await;
    assert_eq!(violation(mismatch).await, CHECK_VIOLATION);
    let twice = insert(
        new_id(),
        "a",
        "vault",
        serde_json::json!({"backend": "vault"}),
    )
    .await;
    assert_eq!(violation(twice).await, UNIQUE_VIOLATION);
    let plain_http = sqlx::query!(
        "INSERT INTO key_storage_targets (id, name, backend, settings, endpoint, credential_id, path_template)
         VALUES ($1, 'h', 'vault', '{\"backend\": \"vault\"}', 'http://vault.example.test/', $2, 'keys/{key_id}')",
        new_id(),
        credential
    )
    .execute(&pool)
    .await;
    assert_eq!(violation(plain_http).await, CHECK_VIOLATION);

    let org = to_uuid(ids.org);
    let pick = |target: Uuid| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO key_storage_orgs (org_id, target_id, enabled_by) VALUES ($1, $2, 'root')",
                org,
                target
            )
            .execute(&pool)
            .await
        }
    };
    let missing = pick(new_id()).await;
    assert_eq!(violation(missing).await, "23503");
    pick(first).await.unwrap();
    let again = pick(first).await;
    assert_eq!(violation(again).await, UNIQUE_VIOLATION);
}
