//! Constraints of the admin-surface tables (plan P10 Task 2 subset, D18, §8.11.9): runtime SQL
//! on purpose, so the checks run against the DDL itself.

use litellm_test_suite::pg::{TestDb, sqlstate};
use sqlx::Executor;
use ulid::Ulid;
use uuid::Uuid;

async fn org(pool: &sqlx::PgPool) -> Uuid {
    let id = Uuid::from_u128(Ulid::new().0);
    sqlx::query("INSERT INTO organizations (id, name) VALUES ($1, $2)")
        .bind(id)
        .bind(format!("org-{id}"))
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
    sqlx::query(
        "INSERT INTO settings (namespace, owner_org, owner_team, value) VALUES ($1, $2, $3, '{}')",
    )
    .bind(namespace)
    .bind(org)
    .bind(team)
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
            sqlx::query("INSERT INTO ui_assets (kind, content_type, bytes, etag, updated_by) VALUES ($1, $2, $3, 'e', 'u')")
                .bind(kind)
                .bind(content_type)
                .bind(bytes)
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
    let check = sqlx::query_scalar::<_, String>(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'api_keys'::regclass AND contype = 'c' AND pg_get_constraintdef(oid) LIKE '%origin%'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(check.contains("'playground'"), "{check}");
}
