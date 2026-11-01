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
