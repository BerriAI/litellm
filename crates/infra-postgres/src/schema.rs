//! Startup verification that the database was built from the schema this binary embeds.

use sqlx::PgPool;

/// SHA-256 of `scripts/schema.sql` at build time.
pub const SCHEMA_SHA256: &str = env!("LITELLM_SCHEMA_SHA256");

/// Why the database does not match this binary's schema.
#[derive(Debug, thiserror::Error)]
pub enum SchemaError {
    /// `schema_meta` has no row.
    #[error("schema_meta has no row")]
    Missing,
    /// `schema_meta` records another schema hash.
    #[error("schema hash mismatch: binary expects {expected}, database has {found}")]
    Mismatch { expected: String, found: String },
    /// The check query failed.
    #[error("database error: {0}")]
    Db(#[from] sqlx::Error),
}

/// Confirms `schema_meta` holds exactly the hash of the schema this binary was built with.
pub async fn verify_schema(pool: &PgPool) -> Result<(), SchemaError> {
    let found = sqlx::query_scalar!("SELECT schema_sha256 FROM schema_meta WHERE id = 1")
        .fetch_optional(pool)
        .await?;
    match found {
        None => Err(SchemaError::Missing),
        Some(found) if found == SCHEMA_SHA256 => Ok(()),
        Some(found) => Err(SchemaError::Mismatch {
            expected: SCHEMA_SHA256.to_owned(),
            found,
        }),
    }
}

/// The schema this binary was built for, without the trailing psql statement of
/// `scripts/schema.sql` (the build script writes it and checks that the statement is the last one).
pub const SCHEMA_SQL: &str = include_str!(concat!(env!("OUT_DIR"), "/schema_body.sql"));

/// Transaction-scoped advisory lock key held by `init_empty`, so two instances installing at the
/// same time run the schema once and the other sees it initialised.
const SCHEMA_INIT_LOCK_KEY: i64 = 0x4c49_5445_4c4c_4d53;

/// What `init_empty` found and did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitOutcome {
    /// The database had no tables; the schema was created and `schema_meta` written.
    Created,
    /// `schema_meta` already holds this binary's hash; nothing was executed.
    AlreadyInitialized,
}

/// Why `init_empty` refused or failed.
#[derive(Debug, thiserror::Error)]
pub enum InitError {
    /// The database holds tables that are not this binary's schema; nothing was changed.
    #[error("the database is not empty ({tables} tables) and is not this binary's schema")]
    NotEmpty { tables: usize },
    /// A statement failed; the transaction was rolled back.
    #[error("database error: {0}")]
    Db(#[from] sqlx::Error),
}

/// Installs the embedded schema into an empty database, in one transaction.
pub async fn init_empty(pool: &PgPool) -> Result<InitOutcome, InitError> {
    apply_schema(pool, SCHEMA_SQL, SCHEMA_SHA256).await
}

/// Applies `body` and records `sha256` in `schema_meta` when `public` has no tables; returns
/// `AlreadyInitialized` without executing anything when `schema_meta` already holds `sha256`.
/// `body` holds PL/pgSQL `$$` function bodies, so it must run whole through the simple query
/// protocol and cannot be split at semicolons. It is `&'static str` so only a compile-time constant
/// (the embedded schema, or a test's literal) can ever reach `raw_sql`, never a runtime string.
#[allow(clippy::disallowed_methods)] // `sqlx::raw_sql` on a `&'static str` constant only
pub async fn apply_schema(
    pool: &PgPool,
    body: &'static str,
    sha256: &str,
) -> Result<InitOutcome, InitError> {
    let mut tx = pool.begin().await?;
    sqlx::query!("SELECT pg_advisory_xact_lock($1)", SCHEMA_INIT_LOCK_KEY)
        .execute(&mut *tx)
        .await?;
    let tables = sqlx::query_scalar!(
        r#"SELECT count(*) AS "count!" FROM information_schema.tables
           WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"#
    )
    .fetch_one(&mut *tx)
    .await?;
    if tables > 0 {
        let meta = sqlx::query_scalar!("SELECT to_regclass('public.schema_meta')::text")
            .fetch_one(&mut *tx)
            .await?;
        if meta.is_some() {
            let found = sqlx::query_scalar!("SELECT schema_sha256 FROM schema_meta WHERE id = 1")
                .fetch_optional(&mut *tx)
                .await?;
            if found.as_deref() == Some(sha256) {
                return Ok(InitOutcome::AlreadyInitialized);
            }
        }
        return Err(InitError::NotEmpty {
            tables: usize::try_from(tables).unwrap_or(usize::MAX),
        });
    }
    sqlx::raw_sql(body).execute(&mut *tx).await?;
    sqlx::query!(
        "INSERT INTO schema_meta (id, schema_sha256) VALUES (1, $1)",
        sha256
    )
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(InitOutcome::Created)
}
