//! Raises REPLICA IDENTITY to FULL on LiteLLM's tables. Logical-replication consumers need it to reconstruct the old
//! row of an UPDATE or DELETE, and every table a migration creates starts at the PostgreSQL default, so the setting
//! is re-applied after each migration run when the operator asks for it.

use std::time::Duration;

use tokio::time::Instant;

use crate::{Connector, Error, conn, session::identifier};

const REPLICA_IDENTITY_FULL: &str = r"DO $$
DECLARE
    target regclass;
BEGIN
    SET LOCAL lock_timeout = '5s';
    FOR target IN
        SELECT c.oid::regclass
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind = 'r'
          AND c.relreplident <> 'f'
          AND n.nspname = ANY (current_schemas(false))
          AND c.relname LIKE 'LiteLLM\_%'
    LOOP
        BEGIN
            EXECUTE format('ALTER TABLE %s REPLICA IDENTITY FULL', target);
        EXCEPTION WHEN lock_not_available THEN
            RAISE WARNING 'REPLICA IDENTITY FULL skipped for %: table busy, retrying next run', target;
        END;
    END LOOP;
END
$$";

async fn apply<C: Connector>(connector: &C, schema: &str, timeout: Duration) -> Result<(), Error> {
    let mut conn = conn::open(Instant::now() + timeout, connector.coordinator()).await?;
    conn.batch(&format!(
        "BEGIN; SET LOCAL search_path TO {}; SET LOCAL statement_timeout = {}; {REPLICA_IDENTITY_FULL}; COMMIT",
        identifier(schema),
        timeout.as_millis().max(1)
    ))
    .await?;
    Ok(())
}

/// Sets REPLICA IDENTITY FULL on every LiteLLM table in `schema` that is not FULL yet, skipping a table busy for
/// over 5 seconds until the next run. Never fails a deploy: the answer says whether the statement applied.
pub async fn apply_replica_identity_full<C: Connector>(
    connector: &C,
    schema: &str,
    timeout: Duration,
) -> bool {
    match apply(connector, schema, timeout).await {
        Ok(()) => {
            tracing::info!("REPLICA IDENTITY FULL applied to LiteLLM tables");
            true
        }
        Err(error) => {
            tracing::error!(
                "Failed to set REPLICA IDENTITY FULL. Check the migration user's table ownership and database \
                 connection. {}",
                litellm_error::Report::new(&error)
            );
            false
        }
    }
}
