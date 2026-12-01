//! Constraints of the admin-surface tables (plan P10 Task 2 subset, D18, §8.11.9): rows the DDL
//! must refuse are inserted and the SQLSTATE read back.

use litellm_test_suite::pg::{TestDb, sqlstate};
use sqlx::Executor;
use ulid::Ulid;
use uuid::Uuid;

async fn org(pool: &sqlx::PgPool) -> Uuid {
    let id = Uuid::from_u128(Ulid::new().0);
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, $2)",
        id,
        format!("org-{id}")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn insert_setting(
    pool: &sqlx::PgPool,
    namespace: &str,
    org: Option<Uuid>,
    team: Option<Uuid>,
) -> Result<(), String> {
    sqlx::query!(
        "INSERT INTO settings (namespace, owner_org, owner_team, value) VALUES ($1, $2, $3, '{}')",
        namespace,
        org,
        team
    )
    .execute(pool)
    .await
    .map(|_| ())
    .map_err(|e| sqlstate(e).unwrap_or_default())
}

#[tokio::test]
async fn settings_key_is_namespace_org_team_with_nulls_not_distinct() {
    let db = TestDb::fresh("schema_admin_settings").unwrap();
    let pool = db.pool().await.unwrap();
    insert_setting(&pool, "pricing", None, None).await.unwrap();
    // Two global rows of one namespace collide (NULLS NOT DISTINCT).
    assert_eq!(
        insert_setting(&pool, "pricing", None, None).await,
        Err("23505".to_owned())
    );
    // An organization override coexists with the global row.
    let owner = org(&pool).await;
    insert_setting(&pool, "pricing", Some(owner), None)
        .await
        .unwrap();
    // A team owner without an organization is refused.
    assert_eq!(
        insert_setting(&pool, "request-logging", None, Some(Uuid::from_u128(1))).await,
        Err("23514".to_owned())
    );
    // An unknown namespace is refused.
    assert_eq!(
        insert_setting(&pool, "nonsense", None, None).await,
        Err("23514".to_owned())
    );
}

#[tokio::test]
async fn ui_asset_over_512_kib_or_empty_is_rejected_and_kinds_are_fixed() {
    let db = TestDb::fresh("schema_admin_assets").unwrap();
    let pool = db.pool().await.unwrap();
    let insert = |kind: &'static str, content_type: &'static str, bytes: Vec<u8>| {
        let pool = pool.clone();
        async move {
            sqlx::query!(
                "INSERT INTO ui_assets (kind, content_type, bytes, etag, updated_by) VALUES ($1, $2, $3, 'e', 'u')",
                kind,
                content_type,
                bytes
            )
            .execute(&pool)
                .await
                .map(|_| ())
                .map_err(|e| sqlstate(e).unwrap_or_default())
        }
    };
    assert_eq!(
        insert("logo", "image/png", vec![0; 524_289]).await,
        Err("23514".to_owned())
    );
    assert_eq!(
        insert("logo", "image/png", Vec::new()).await,
        Err("23514".to_owned())
    );
    assert_eq!(
        insert("logo", "image/svg+xml", vec![1]).await,
        Err("23514".to_owned())
    );
    assert_eq!(
        insert("banner", "image/png", vec![1]).await,
        Err("23514".to_owned())
    );
    insert("logo", "image/png", vec![0; 524_288]).await.unwrap();
    assert_eq!(
        insert("logo", "image/png", vec![1]).await,
        Err("23505".to_owned()),
        "one row per kind"
    );
    pool.execute("SELECT 1").await.unwrap();
}

#[tokio::test]
async fn playground_origin_is_accepted_for_api_keys() {
    let db = TestDb::fresh("schema_admin_origin").unwrap();
    let pool = db.pool().await.unwrap();
    let check = sqlx::query_scalar!(
        r#"SELECT pg_get_constraintdef(oid) AS "def!" FROM pg_constraint WHERE conrelid = 'api_keys'::regclass AND contype = 'c' AND pg_get_constraintdef(oid) LIKE '%origin%'"#,
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(check.contains("'playground'"), "{check}");
}

/// Runs one statement and returns its SQLSTATE, `None` on success.
async fn state_of(pool: &sqlx::PgPool, sql: &str) -> Option<String> {
    match pool.execute(sql).await {
        Ok(_) => None,
        Err(e) => Some(sqlstate(e).unwrap_or_default()),
    }
}

#[tokio::test]
async fn audit_log_rejects_update_delete_and_truncate() {
    let db = TestDb::fresh("schema_admin_audit").unwrap();
    let pool = db.pool().await.unwrap();
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id) \
             VALUES (gen_random_uuid(), 'system', 'a', 'x.y', 'k', 't')"
        )
        .await,
        None
    );
    for statement in [
        "UPDATE audit_log SET action = 'z.z'",
        "DELETE FROM audit_log",
        "TRUNCATE audit_log",
    ] {
        assert_eq!(
            state_of(&pool, statement).await.as_deref(),
            Some("42501"),
            "{statement}"
        );
    }
    let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(rows, 1, "the refused statements left the row");
}

#[tokio::test]
async fn limit_template_and_inline_policy_are_exclusive() {
    let db = TestDb::fresh("schema_admin_limit_source").unwrap();
    let pool = db.pool().await.unwrap();
    let owner = org(&pool).await;
    let template = Uuid::from_u128(Ulid::new().0);
    sqlx::query!(
        "INSERT INTO limit_policy_templates (id, owner_org, name, policy) VALUES ($1, NULL, 'gold', '{}')",
        template
    )
    .execute(&pool)
    .await
    .unwrap();
    // A second live template of the same name and owner collides, also for a global one.
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO limit_policy_templates (id, name, policy) VALUES (gen_random_uuid(), 'gold', '{}')"
        )
        .await
        .as_deref(),
        Some("23505")
    );
    let team = Uuid::from_u128(Ulid::new().0);
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name, limit_template_id) VALUES ($1, $2, 't1', $3)",
        team,
        owner,
        template
    )
    .execute(&pool)
    .await
    .unwrap();
    // teams: both set is refused.
    assert_eq!(
        state_of(
            &pool,
            &format!("UPDATE teams SET limit_policy = '{{}}' WHERE id = '{team}'")
        )
        .await
        .as_deref(),
        Some("23514")
    );
    // end_users: both set is refused at insert.
    let end_user = state_of(
        &pool,
        &format!(
            "INSERT INTO end_users (id, org_id, external_id, limit_policy, limit_template_id) \
             VALUES (gen_random_uuid(), '{owner}', 'e1', '{{}}', '{template}')"
        ),
    )
    .await;
    assert_eq!(end_user.as_deref(), Some("23514"));
    // api_keys: a template needs a lineage root without an inline policy.
    let user = Uuid::from_u128(Ulid::new().0);
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, 'k@example.test')",
        user
    )
    .execute(&pool)
    .await
    .unwrap();
    let key = Uuid::from_u128(Ulid::new().0);
    let both = state_of(
        &pool,
        &format!(
            "INSERT INTO api_keys (id, org_id, team_id, state, owner_user_id, lineage_root_id, limit_policy, limit_template_id) \
             VALUES ('{key}', '{owner}', '{team}', 'expired', '{user}', '{key}', '{{}}', '{template}')"
        ),
    )
    .await;
    assert_eq!(both.as_deref(), Some("23514"));
    let root = state_of(
        &pool,
        &format!(
            "INSERT INTO api_keys (id, org_id, team_id, state, owner_user_id, lineage_root_id, limit_template_id) \
             VALUES ('{key}', '{owner}', '{team}', 'expired', '{user}', '{key}', '{template}')"
        ),
    )
    .await;
    assert_eq!(root, None);
}

#[tokio::test]
async fn snooze_longer_than_30_days_is_rejected() {
    let db = TestDb::fresh("schema_admin_snooze").unwrap();
    let pool = db.pool().await.unwrap();
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO system_warning_acks (warning_id, scope, kind, acked_by, created_at, until) \
             VALUES ('w1', 'platform', 'snooze', 'u', now(), now() + interval '31 days')"
        )
        .await
        .as_deref(),
        Some("23514")
    );
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO system_warning_acks (warning_id, scope, kind, acked_by, created_at, until) \
             VALUES ('w1', 'platform', 'snooze', 'u', now(), now() + interval '30 days')"
        )
        .await,
        None
    );
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO system_warning_acks (warning_id, scope, kind, acked_by, until) \
             VALUES ('w2', 'platform', 'mute', 'u', now())"
        )
        .await
        .as_deref(),
        Some("23514"),
        "only ignore and snooze exist"
    );
}

#[tokio::test]
async fn export_chunk_over_8_mib_is_rejected_and_range_must_be_forward() {
    let db = TestDb::fresh("schema_admin_export").unwrap();
    let pool = db.pool().await.unwrap();
    let export = Uuid::from_u128(Ulid::new().0);
    sqlx::query!(
        "INSERT INTO spend_exports (id, requested_by, format, range_from, range_to, state) \
         VALUES ($1, 'u', 'csv', now() - interval '1 day', now(), 'queued')",
        export
    )
    .execute(&pool)
    .await
    .unwrap();
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO spend_exports (id, requested_by, format, range_from, range_to, state) \
             VALUES (gen_random_uuid(), 'u', 'csv', now(), now(), 'queued')"
        )
        .await
        .as_deref(),
        Some("23514"),
        "range_to must be after range_from"
    );
    let oversized = vec![0u8; 8_388_609];
    let refused = sqlx::query!(
        "INSERT INTO spend_export_chunks (export_id, seq, content) VALUES ($1, 0, $2)",
        export,
        oversized
    )
    .execute(&pool)
    .await
    .map(|_| ())
    .map_err(|e| sqlstate(e).unwrap_or_default());
    assert_eq!(refused, Err("23514".to_owned()));
    let fitting = vec![0u8; 8_388_608];
    sqlx::query!(
        "INSERT INTO spend_export_chunks (export_id, seq, content) VALUES ($1, 0, $2)",
        export,
        fitting
    )
    .execute(&pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn cost_adjustment_needs_exactly_one_target_and_discount_below_one() {
    let db = TestDb::fresh("schema_admin_cost_adjustment").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query!("INSERT INTO price_override_versions (revision, content) VALUES (0, '{}')")
        .execute(&pool)
        .await
        .unwrap();
    let provider_row = |discount: &str| {
        format!(
            "INSERT INTO cost_adjustments (id, provider, discount, effective_from, overrides_revision, created_by) \
             VALUES (gen_random_uuid(), 'openai', {discount}, now(), 0, 'u')"
        )
    };
    assert_eq!(state_of(&pool, &provider_row("0.1")).await, None);
    assert_eq!(
        state_of(&pool, &provider_row("1")).await.as_deref(),
        Some("23514"),
        "a discount of 100% is refused"
    );
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO cost_adjustments (id, effective_from, overrides_revision, created_by) \
             VALUES (gen_random_uuid(), now(), 0, 'u')"
        )
        .await
        .as_deref(),
        Some("23514"),
        "neither a provider nor a model group"
    );
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO cost_adjustments (id, provider, margin, effective_from, overrides_revision, created_by) \
             VALUES (gen_random_uuid(), 'openai', -1, now(), 0, 'u')"
        )
        .await
        .as_deref(),
        Some("23514"),
        "a negative margin is refused"
    );
    assert_eq!(
        state_of(
            &pool,
            "INSERT INTO cost_adjustments (id, provider, effective_from, overrides_revision, created_by) \
             VALUES (gen_random_uuid(), 'openai', now(), 99, 'u')"
        )
        .await
        .as_deref(),
        Some("23503"),
        "the overrides revision must exist"
    );
}
