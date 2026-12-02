//! `init_empty`: the schema installed by the binary itself (design §8.27.4, no migrations).

use litellm_infra_postgres::schema::{
    InitError, InitOutcome, SCHEMA_SHA256, SCHEMA_SQL, apply_schema, init_empty, verify_schema,
};
use litellm_test_suite::pg::TestDb;
use sqlx::PgPool;

const TRAILING_STATEMENT: &str =
    "INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');";

type Column = (String, String, String, String, Option<String>);

async fn tables(pool: &PgPool) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT table_name::text AS "table_name!" FROM information_schema.tables
           WHERE table_schema = 'public' AND table_type = 'BASE TABLE' ORDER BY 1"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

async fn columns(pool: &PgPool) -> Vec<Column> {
    sqlx::query!(
        r#"SELECT table_name::text AS "table_name!", column_name::text AS "column_name!",
                  data_type::text AS "data_type!", is_nullable::text AS "is_nullable!",
                  column_default::text AS column_default
           FROM information_schema.columns WHERE table_schema = 'public'
           ORDER BY table_name, ordinal_position"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| {
        (
            row.table_name,
            row.column_name,
            row.data_type,
            row.is_nullable,
            row.column_default,
        )
    })
    .collect()
}

/// The `schema_meta` row as text, `applied_at` included: a rewritten row would change it.
async fn meta(pool: &PgPool) -> (String, String) {
    let row = sqlx::query!(
        r#"SELECT schema_sha256, applied_at::text AS "applied_at!" FROM schema_meta WHERE id = 1"#
    )
    .fetch_one(pool)
    .await
    .unwrap();
    (row.schema_sha256, row.applied_at)
}

#[tokio::test]
async fn init_on_empty_database_creates_schema_and_verify_passes() {
    let db = TestDb::empty("schema_init_empty").unwrap();
    let pool = db.pool().await.unwrap();
    assert_eq!(init_empty(&pool).await.unwrap(), InitOutcome::Created);
    verify_schema(&pool).await.unwrap();
    assert_eq!(meta(&pool).await.0, SCHEMA_SHA256);
}

#[tokio::test]
async fn second_init_is_a_noop_and_executes_no_statements() {
    let db = TestDb::empty("schema_init_repeat").unwrap();
    let pool = db.pool().await.unwrap();
    init_empty(&pool).await.unwrap();
    let (tables_before, columns_before, meta_before) =
        (tables(&pool).await, columns(&pool).await, meta(&pool).await);
    assert_eq!(
        init_empty(&pool).await.unwrap(),
        InitOutcome::AlreadyInitialized
    );
    assert_eq!(tables(&pool).await, tables_before);
    assert_eq!(columns(&pool).await, columns_before);
    assert_eq!(meta(&pool).await, meta_before);
}

#[tokio::test]
async fn init_refuses_foreign_non_empty_database_and_changes_nothing() {
    let db = TestDb::empty("schema_init_foreign").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query!("CREATE TABLE foreign_thing (id integer)")
        .execute(&pool)
        .await
        .unwrap();
    let error = init_empty(&pool).await.unwrap_err();
    assert!(
        matches!(error, InitError::NotEmpty { tables: 1 }),
        "{error}"
    );
    assert_eq!(tables(&pool).await, vec!["foreign_thing".to_owned()]);
}

#[tokio::test]
async fn init_refuses_a_database_with_another_schema_hash() {
    let db = TestDb::fresh("schema_init_other_hash").unwrap();
    let pool = db.pool().await.unwrap();
    sqlx::query!("UPDATE schema_meta SET schema_sha256 = repeat('0', 64) WHERE id = 1")
        .execute(&pool)
        .await
        .unwrap();
    let before = tables(&pool).await;
    let error = init_empty(&pool).await.unwrap_err();
    assert!(matches!(error, InitError::NotEmpty { .. }), "{error}");
    assert_eq!(tables(&pool).await, before);
}

#[tokio::test]
async fn init_is_atomic_on_failure() {
    let db = TestDb::empty("schema_init_atomic").unwrap();
    let pool = db.pool().await.unwrap();
    let body = "CREATE TABLE schema_meta (id smallint PRIMARY KEY, schema_sha256 text NOT NULL, \
                applied_at timestamptz NOT NULL DEFAULT now());\n\
                CREATE TABLE half_done (id integer);\n\
                SELECT 1 / 0;";
    let error = apply_schema(&pool, body, SCHEMA_SHA256).await.unwrap_err();
    assert!(matches!(error, InitError::Db(_)), "{error}");
    assert!(tables(&pool).await.is_empty());
}

#[tokio::test]
async fn init_result_equals_the_template_database_columns() {
    let template = TestDb::fresh("schema_init_template").unwrap();
    let installed = TestDb::empty("schema_init_installed").unwrap();
    let (template_pool, installed_pool) = (
        template.pool().await.unwrap(),
        installed.pool().await.unwrap(),
    );
    init_empty(&installed_pool).await.unwrap();
    assert_eq!(
        columns(&installed_pool).await,
        columns(&template_pool).await
    );
    assert_eq!(tables(&installed_pool).await, tables(&template_pool).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn two_concurrent_inits_create_once_and_both_succeed() {
    let db = TestDb::empty("schema_init_concurrent").unwrap();
    let (first, second) = (db.pool().await.unwrap(), db.pool().await.unwrap());
    let (a, b) = tokio::join!(init_empty(&first), init_empty(&second));
    let mut outcomes = [a.unwrap(), b.unwrap()];
    outcomes.sort_by_key(|outcome| matches!(outcome, InitOutcome::AlreadyInitialized));
    assert_eq!(
        outcomes,
        [InitOutcome::Created, InitOutcome::AlreadyInitialized]
    );
    verify_schema(&first).await.unwrap();
}

#[test]
fn embedded_body_is_schema_sql_minus_its_trailing_psql_statement() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts/schema.sql");
    let file = std::fs::read_to_string(path).unwrap();
    let trimmed = file.trim_end();
    assert!(
        trimmed.ends_with(TRAILING_STATEMENT),
        "scripts/schema.sql must end with the psql statement"
    );
    let body = trimmed.strip_suffix(TRAILING_STATEMENT).unwrap().trim_end();
    assert_eq!(SCHEMA_SQL, body);
    assert!(!SCHEMA_SQL.contains(":'schema_sha256'"));
}
