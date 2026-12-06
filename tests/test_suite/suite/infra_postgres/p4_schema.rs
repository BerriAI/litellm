use std::collections::BTreeMap;

use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::schema::{SCHEMA_SHA256, verify_schema};
use litellm_test_suite::pg::{TestDb, sqlstate};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_test_suite::workspace_root;
use serde_json::json;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

const PRE_P4_SCHEMA_SHA256: &str =
    "bc282f5571aa6b44c908b85bf8039f424df71c6d132598c062fb4b68c546f992";

const CHECK_VIOLATION: &str = "23514";
const UNIQUE_VIOLATION: &str = "23505";
const FOREIGN_KEY_VIOLATION: &str = "23503";
const NOT_NULL_VIOLATION: &str = "23502";

type ColumnSpec = (&'static str, bool);

const NEW_TABLES: &[(&str, &[ColumnSpec])] = &[
    (
        "responses",
        &[
            ("id", false),
            ("team_id", false),
            ("owner_user_id", true),
            ("owner_service_account_id", true),
            ("key_id", false),
            ("model_group_id", false),
            ("origin_deployment_id", true),
            ("previous_response_id", true),
            ("depth", false),
            ("protocol", false),
            ("background", false),
            ("status", false),
            ("cancel_requested_at", true),
            ("input_snapshot", false),
            ("output_items", false),
            ("response_envelope", true),
            ("usage", true),
            ("created_at", false),
            ("expires_at", false),
            ("deleted_at", true),
            ("version", false),
        ],
    ),
    (
        "response_items",
        &[
            ("team_id", false),
            ("content_hash", false),
            ("body_enc", false),
            ("created_at", false),
        ],
    ),
    (
        "response_events",
        &[
            ("response_id", false),
            ("seq", false),
            ("event_type", false),
            ("payload_enc", false),
            ("created_at", false),
        ],
    ),
    (
        "provider_conversations",
        &[
            ("conversation_id", false),
            ("team_id", false),
            ("owner_user_id", true),
            ("owner_service_account_id", true),
            ("credential_id", false),
            ("created_at", false),
        ],
    ),
    (
        "managed_resources",
        &[
            ("id", false),
            ("internal_id", false),
            ("kind", false),
            ("parent_id", true),
            ("team_id", false),
            ("owner_user_id", true),
            ("owner_service_account_id", true),
            ("key_id", false),
            ("state", false),
            ("placement", false),
            ("min_bindings", false),
            ("min_bindings_any", false),
            ("purpose", true),
            ("metadata", false),
            ("bytes", true),
            ("created_at", false),
            ("expires_at", true),
            ("deleted_at", true),
            ("version", false),
        ],
    ),
    (
        "managed_resource_bindings",
        &[
            ("resource_id", false),
            ("deployment_id", false),
            ("provider_resource_id_enc", false),
            ("state", false),
            ("attempts", false),
            ("last_error", true),
            ("updated_at", false),
        ],
    ),
    (
        "async_jobs",
        &[
            ("job_id", false),
            ("internal_id", false),
            ("kind", false),
            ("operation_id", false),
            ("team_id", false),
            ("owner_user_id", true),
            ("owner_service_account_id", true),
            ("deployment_id", false),
            ("provider_job_ref", true),
            ("state", false),
            ("provider_status", true),
            ("next_poll_at", true),
            ("poll_owner", true),
            ("poll_generation", false),
            ("poll_lease_until", true),
            ("deadline_at", false),
            ("cancel_requested_at", true),
            ("last_error", true),
            ("created_at", false),
            ("finalized_at", true),
            ("state_changed_at", false),
        ],
    ),
    (
        "enqueued_token_reservations",
        &[
            ("operation_id", false),
            ("scope_kind", false),
            ("scope_id", false),
            ("tokens", false),
            ("created_at", false),
            ("released_at", true),
        ],
    ),
    (
        "batch_input_bounds",
        &[
            ("file_id", false),
            ("endpoint", false),
            ("model_group_id", false),
            ("line_count", false),
            ("input_token_bound", false),
            ("output_token_bound", false),
            ("image_units_bound", false),
            ("computed_with", false),
        ],
    ),
    (
        "passthrough_endpoints",
        &[
            ("id", false),
            ("org_id", true),
            ("path", false),
            ("target", false),
            ("inject_credential_id", true),
            ("auth", false),
            ("cost_per_request", false),
            ("max_cost_per_request", true),
            ("usage_parser", true),
            ("body_limit_bytes", true),
            ("allow_streaming", false),
            ("methods", false),
            ("include_subpath", false),
            ("allowed_headers", false),
            ("created_at", false),
            ("updated_at", false),
            ("version", false),
            ("deleted_at", true),
        ],
    ),
];

const ADDED_COLUMNS: &[(&str, &str, bool)] = &[
    ("billing_operations", "response_id", true),
    ("api_keys", "allowed_passthrough_routes", true),
    ("api_keys", "denied_passthrough_routes", true),
    ("teams", "store_policy", true),
];

async fn columns_by_table(pool: &PgPool) -> BTreeMap<String, BTreeMap<String, bool>> {
    let tables: Vec<String> = NEW_TABLES
        .iter()
        .map(|(table, _)| (*table).to_owned())
        .chain(
            ADDED_COLUMNS
                .iter()
                .map(|(table, _, _)| (*table).to_owned()),
        )
        .collect();
    let rows = sqlx::query!(
        r#"SELECT table_name::text AS "table_name!", column_name::text AS "column_name!",
                  (is_nullable::text = 'YES') AS "nullable!"
           FROM information_schema.columns
           WHERE table_schema = current_schema() AND table_name::text = ANY($1)"#,
        &tables
    )
    .fetch_all(pool)
    .await
    .unwrap();
    let mut out: BTreeMap<String, BTreeMap<String, bool>> = BTreeMap::new();
    for row in rows {
        out.entry(row.table_name)
            .or_default()
            .insert(row.column_name, row.nullable);
    }
    out
}

#[tokio::test]
async fn p4_tables_exist_with_design_columns() {
    let db = TestDb::fresh("p4_schema_columns").unwrap();
    let pool = db.pool().await.unwrap();
    let actual = columns_by_table(&pool).await;
    for (table, columns) in NEW_TABLES {
        let expected: BTreeMap<String, bool> = columns
            .iter()
            .map(|(name, nullable)| ((*name).to_owned(), *nullable))
            .collect();
        assert_eq!(actual.get(*table), Some(&expected), "table {table}");
    }
    for (table, column, nullable) in ADDED_COLUMNS {
        let found = actual.get(*table).and_then(|cols| cols.get(*column));
        assert_eq!(found, Some(nullable), "column {table}.{column}");
    }
}

async fn tenant(pool: &PgPool) -> FixtureIds {
    TenantFixture::insert_org_team_key(pool).await.unwrap()
}

async fn insert_group(pool: &PgPool) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO model_groups (id, name) VALUES ($1, $2)",
        id,
        format!("group-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn insert_deployment(pool: &PgPool, group: Uuid) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model) \
         VALUES ($1, $2, 'openai', $3, 'gpt-test')",
        id,
        group,
        json!({})
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn insert_response(
    pool: &PgPool,
    t: FixtureIds,
    group: Uuid,
    id: &str,
    status: &str,
    background: bool,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO responses (id, team_id, owner_user_id, key_id, model_group_id, protocol, \
         background, status, expires_at) \
         VALUES ($1, $2, $3, $4, $5, 'responses', $6, $7, now() + interval '30 days')",
        id,
        to_uuid(t.team),
        to_uuid(t.user),
        to_uuid(t.key),
        group,
        background,
        status
    )
    .execute(pool)
    .await
    .map(|_| ())
}

#[tokio::test]
async fn responses_status_check_rejects_deleted() {
    let db = TestDb::fresh("p4_schema_responses_status").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let group = insert_group(&pool).await;

    insert_response(&pool, t, group, "resp_ok", "completed", false)
        .await
        .unwrap();
    for status in ["deleted", "expired"] {
        let err = insert_response(&pool, t, group, "resp_bad", status, true)
            .await
            .unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION), "{status}");
    }
}

#[tokio::test]
async fn responses_in_flight_status_requires_background() {
    let db = TestDb::fresh("p4_schema_responses_background").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let group = insert_group(&pool).await;

    for status in ["queued", "in_progress", "cancelled"] {
        let err = insert_response(&pool, t, group, "resp_fg", status, false)
            .await
            .unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION), "{status}");
    }
    insert_response(&pool, t, group, "resp_bg", "queued", true)
        .await
        .unwrap();
}

#[tokio::test]
async fn responses_require_exactly_one_owner() {
    let db = TestDb::fresh("p4_schema_responses_owner").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let group = insert_group(&pool).await;

    let err = sqlx::query!(
        "INSERT INTO responses (id, team_id, key_id, model_group_id, protocol, status, expires_at) \
         VALUES ('resp_orphan', $1, $2, $3, 'responses', 'completed', now())",
        to_uuid(t.team),
        to_uuid(t.key),
        group
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

#[tokio::test]
async fn response_items_dedup_key_is_team_scoped() {
    let db = TestDb::fresh("p4_schema_items").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let other_team = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 'second-team')",
        other_team,
        to_uuid(t.org)
    )
    .execute(&pool)
    .await
    .unwrap();

    let hash = vec![7u8; 32];
    let insert = |team: Uuid, hash: Vec<u8>| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO response_items (team_id, content_hash, body_enc) VALUES ($1, $2, '\\x00')",
                team,
                hash
            )
            .execute(&pool)
            .await
        }
    };
    insert(to_uuid(t.team), hash.clone()).await.unwrap();
    insert(other_team, hash.clone()).await.unwrap();
    let err = insert(to_uuid(t.team), hash).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    let err = insert(to_uuid(t.team), vec![1u8; 31]).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
}

async fn insert_resource(
    pool: &PgPool,
    t: FixtureIds,
    id: &str,
    internal_id: Uuid,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO managed_resources (id, internal_id, kind, team_id, owner_user_id, key_id, state) \
         VALUES ($1, $2, 'batch', $3, $4, $5, 'active')",
        id,
        internal_id,
        to_uuid(t.team),
        to_uuid(t.user),
        to_uuid(t.key)
    )
    .execute(pool)
    .await
    .map(|_| ())
}

async fn insert_job(
    pool: &PgPool,
    t: FixtureIds,
    deployment: Uuid,
    job_id: &str,
    internal_id: Uuid,
    operation_id: Uuid,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "INSERT INTO async_jobs (job_id, internal_id, kind, operation_id, team_id, owner_user_id, \
         deployment_id, provider_job_ref, state, deadline_at) \
         VALUES ($1, $2, 'batch', $3, $4, $5, $6, '\\x01', 'running', now() + interval '1 day')",
        job_id,
        internal_id,
        operation_id,
        to_uuid(t.team),
        to_uuid(t.user),
        deployment
    )
    .execute(pool)
    .await
    .map(|_| ())
}

#[tokio::test]
async fn async_jobs_operation_id_is_unique() {
    let db = TestDb::fresh("p4_schema_jobs_operation").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let deployment = insert_deployment(&pool, insert_group(&pool).await).await;
    let (internal_a, internal_b) = (to_uuid(Ulid::new()), to_uuid(Ulid::new()));
    insert_resource(&pool, t, "batch-lgw_a", internal_a)
        .await
        .unwrap();
    insert_resource(&pool, t, "batch-lgw_b", internal_b)
        .await
        .unwrap();

    let operation = to_uuid(Ulid::new());
    insert_job(&pool, t, deployment, "batch-lgw_a", internal_a, operation)
        .await
        .unwrap();
    let err = insert_job(&pool, t, deployment, "batch-lgw_b", internal_b, operation)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
}

#[tokio::test]
async fn managed_resource_and_job_internal_ids_are_unique_uuids() {
    let db = TestDb::fresh("p4_schema_internal_ids").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let deployment = insert_deployment(&pool, insert_group(&pool).await).await;
    let internal = to_uuid(Ulid::new());
    insert_resource(&pool, t, "batch-lgw_a", internal)
        .await
        .unwrap();

    let err = insert_resource(&pool, t, "batch-lgw_b", internal)
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));

    let err = insert_job(
        &pool,
        t,
        deployment,
        "batch-lgw_a",
        to_uuid(Ulid::new()),
        to_uuid(Ulid::new()),
    )
    .await
    .unwrap_err();
    assert_eq!(
        sqlstate(err).as_deref(),
        Some(FOREIGN_KEY_VIOLATION),
        "a job's internal_id must be the one of its managed resource"
    );
    insert_job(
        &pool,
        t,
        deployment,
        "batch-lgw_a",
        internal,
        to_uuid(Ulid::new()),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn async_jobs_provider_ref_is_required_once_accepted() {
    let db = TestDb::fresh("p4_schema_jobs_ref").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let deployment = insert_deployment(&pool, insert_group(&pool).await).await;
    let internal = to_uuid(Ulid::new());
    insert_resource(&pool, t, "batch-lgw_a", internal)
        .await
        .unwrap();

    let insert = |state: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO async_jobs (job_id, internal_id, kind, operation_id, team_id, \
                 owner_user_id, deployment_id, state, deadline_at) \
                 VALUES ('batch-lgw_a', $1, 'batch', $2, $3, $4, $5, $6, now())",
                internal,
                to_uuid(Ulid::new()),
                to_uuid(t.team),
                to_uuid(t.user),
                deployment,
                state
            )
            .execute(&pool)
            .await
        }
    };
    let err = insert("running").await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    insert("failed_to_submit").await.unwrap();
}

#[tokio::test]
async fn billing_operations_response_id_is_indexed() {
    let db = TestDb::fresh("p4_schema_op_response_index").unwrap();
    let pool = db.pool().await.unwrap();
    let predicates = sqlx::query_scalar!(
        r#"SELECT pg_get_expr(i.indpred, i.indrelid) AS "predicate"
           FROM pg_index i
           JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY (i.indkey)
           WHERE i.indrelid = 'billing_operations'::regclass AND a.attname = 'response_id'"#
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        predicates,
        vec![Some("(response_id IS NOT NULL)".to_owned())]
    );
}

#[tokio::test]
async fn enqueued_reservations_reject_negative_tokens() {
    let db = TestDb::fresh("p4_schema_enqueued").unwrap();
    let pool = db.pool().await.unwrap();
    let insert = |scope_kind: &'static str, tokens: i64| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO enqueued_token_reservations (operation_id, scope_kind, scope_id, tokens) \
                 VALUES ($1, $2, 'scope', $3)",
                to_uuid(Ulid::new()),
                scope_kind,
                tokens
            )
            .execute(&pool)
            .await
        }
    };
    let err = insert("key", -1).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let err = insert("org", 1).await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    insert("key", 0).await.unwrap();
    insert("team", 5).await.unwrap();
}

#[tokio::test]
async fn passthrough_auth_none_is_global_and_credentialless() {
    let db = TestDb::fresh("p4_schema_passthrough").unwrap();
    let pool = db.pool().await.unwrap();
    let t = tenant(&pool).await;
    let insert = |org: Option<Uuid>, path: &'static str, auth: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO passthrough_endpoints (id, org_id, path, target, auth, cost_per_request) \
                 VALUES ($1, $2, $3, 'https://upstream.invalid', $4, 0)",
                to_uuid(Ulid::new()),
                org,
                path,
                auth
            )
            .execute(&pool)
            .await
        }
    };
    let err = insert(Some(to_uuid(t.org)), "/org-open", "none")
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));
    let err = insert(None, "no-slash", "required").await.unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(CHECK_VIOLATION));

    insert(None, "/open", "none").await.unwrap();
    insert(Some(to_uuid(t.org)), "/mine", "required")
        .await
        .unwrap();
    let err = insert(Some(to_uuid(t.org)), "/mine", "required")
        .await
        .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(UNIQUE_VIOLATION));
    let err = insert(None, "/open", "required").await.unwrap_err();
    assert_eq!(
        sqlstate(err).as_deref(),
        Some(UNIQUE_VIOLATION),
        "global paths are unique although org_id is NULL"
    );
    // Rulings 107 and 113: an endpoint without a stated price cannot be stored at all.
    let err = sqlx::query!(
        "INSERT INTO passthrough_endpoints (id, path, target) \
         VALUES ($1, '/unpriced', 'https://upstream.invalid')",
        to_uuid(Ulid::new()),
    )
    .execute(&pool)
    .await
    .unwrap_err();
    assert_eq!(sqlstate(err).as_deref(), Some(NOT_NULL_VIOLATION));
}

#[tokio::test]
async fn schema_meta_hash_changes_with_p4_ddl() {
    let db = TestDb::fresh("p4_schema_meta_hash").unwrap();
    let pool = db.pool().await.unwrap();
    verify_schema(&pool).await.unwrap();
    let stored = sqlx::query_scalar!("SELECT schema_sha256 FROM schema_meta WHERE id = 1")
        .fetch_one(&pool)
        .await
        .unwrap();
    let file = std::fs::read(workspace_root().join("scripts/schema.sql")).unwrap();
    assert_eq!(stored, hex::encode(Sha256::digest(file)));
    assert_eq!(stored, SCHEMA_SHA256);
    assert_ne!(stored, PRE_P4_SCHEMA_SHA256);
}
