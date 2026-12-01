//! Rebuilds LiteLLM indexes an interrupted `CREATE INDEX CONCURRENTLY` left invalid. A migration deadlock between
//! replicas is the usual cause, and the retried migration skips them because of `IF NOT EXISTS`.

use std::time::Duration;

use tokio::time::Instant;

use crate::{
    Connector, Error, Session,
    conn::{self, Conn, Fault},
    index_build::{UNBOUNDED, release_coordinator_lock, try_coordinator_lock},
    request_log_indexes::is_reindex_leftover,
    session::identifier,
};

/// Only one replica repairs at a time: `litellm` read as a big-endian integer.
const REPAIR_LOCK: i64 = i64::from_be_bytes([0, b'l', b'i', b't', b'e', b'l', b'l', b'm']);

#[derive(Debug, PartialEq, Eq)]
struct InvalidIndex {
    schema: String,
    name: String,
    table_size: String,
}

impl InvalidIndex {
    fn qualified(&self) -> String {
        format!("{}.{}", identifier(&self.schema), identifier(&self.name))
    }

    /// The statement that repairs it and the word the log uses for it.
    fn repair(&self) -> (String, &'static str) {
        if is_reindex_leftover(&self.name) {
            (
                format!("DROP INDEX CONCURRENTLY IF EXISTS {}", self.qualified()),
                "Dropped leftover",
            )
        } else {
            (
                format!("REINDEX INDEX CONCURRENTLY {}", self.qualified()),
                "Rebuilt",
            )
        }
    }
}

async fn invalid_indexes<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
) -> Result<Vec<InvalidIndex>, Fault> {
    let rows = conn
        .query(
            "SELECT n.nspname::text, c.relname::text, pg_size_pretty(pg_table_size(t.oid)) \
             FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_class t ON t.oid = i.indrelid \
             JOIN pg_namespace n ON n.oid = t.relnamespace \
             WHERE NOT i.indisvalid AND c.relkind = 'i' AND n.nspname = $1::text \
             AND t.relname LIKE 'LiteLLM\\_%' \
             AND NOT EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conindid = i.indexrelid) \
             ORDER BY c.relname",
            &[Some(schema)],
        )
        .await?;
    Ok(rows
        .into_iter()
        .filter_map(|row| match <[Option<String>; 3]>::try_from(row) {
            Ok([Some(schema), Some(name), Some(table_size)]) => Some(InvalidIndex {
                schema,
                name,
                table_size,
            }),
            _ => None,
        })
        .collect())
}

/// Repairs one index under the coordinator lock, skipping it when a migration job finished or dropped it in the
/// meantime. False when another process holds the lock.
async fn repair_locked<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    index: &InvalidIndex,
) -> Result<bool, Fault> {
    if !try_coordinator_lock(conn).await? {
        tracing::info!(
            "Another process is building indexes under the migration lock, leaving the invalid index check to the \
             next database setup run"
        );
        return Ok(false);
    }
    let result = async {
        if invalid_indexes(conn, schema).await?.contains(index) {
            let (statement, action) = index.repair();
            match conn.batch(&statement).await {
                Ok(()) => tracing::info!("{action} invalid index {}.{}", index.schema, index.name),
                Err(Fault::Db(error)) => tracing::warn!(
                    "Could not repair invalid index {}.{}, will retry on the next database setup run. If this keeps \
                     happening, run `{statement}` by hand as the index owner. Error: {error}",
                    index.schema,
                    index.name
                ),
                Err(Fault::Timeout) => return Err(Fault::Timeout),
            }
        }
        Ok(true)
    }
    .await;
    release_coordinator_lock(conn).await?;
    result
}

async fn repair_all<C: Connector>(
    connector: &C,
    schema: &str,
    lock_timeout: Duration,
) -> Result<bool, Error> {
    let mut conn = conn::open(Instant::now() + UNBOUNDED, connector.coordinator()).await?;
    conn.batch(&format!(
        "SET statement_timeout = 0; SET lock_timeout = {}",
        lock_timeout.as_millis()
    ))
    .await?;
    let found = invalid_indexes(&mut conn, schema).await?;
    if found.is_empty() {
        return Ok(true);
    }
    let listed: Vec<String> = found
        .iter()
        .map(|index| format!("{} (table size {})", index.name, index.table_size))
        .collect();
    tracing::warn!(
        "Found {} invalid index(es) left by an interrupted CREATE INDEX CONCURRENTLY, rebuilding: {}",
        found.len(),
        listed.join(", ")
    );
    let claimed = conn
        .scalar(
            "SELECT pg_try_advisory_lock($1::bigint)::text",
            &[Some(&REPAIR_LOCK.to_string())],
        )
        .await?;
    if claimed.as_deref() != Some("true") {
        tracing::info!("Another replica is already rebuilding the invalid indexes, skipping");
        return Ok(false);
    }
    for index in &found {
        if !repair_locked(&mut conn, schema, index).await? {
            return Ok(false);
        }
    }
    Ok(invalid_indexes(&mut conn, schema).await?.is_empty())
}

/// Rebuilds the invalid LiteLLM indexes in `schema`, waiting at most `lock_timeout` for each table lock. Never
/// fails: true when no invalid index remains, false when the repair was skipped or failed and waits for the next
/// database setup run.
pub async fn repair_invalid_indexes<C: Connector>(
    connector: &C,
    schema: &str,
    lock_timeout: Duration,
) -> bool {
    repair_all(connector, schema, lock_timeout)
        .await
        .unwrap_or_else(|error| {
            tracing::warn!(
                "Could not check for invalid indexes, will retry on the next database setup run. Error: {}",
                litellm_error::Report::new(&error)
            );
            false
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn index(name: &str) -> InvalidIndex {
        InvalidIndex {
            schema: "public".into(),
            name: name.into(),
            table_size: "8192 bytes".into(),
        }
    }

    #[rstest]
    #[case::interrupted_build(
        "LiteLLM_SpendLogs_session_id_idx",
        r#"REINDEX INDEX CONCURRENTLY "public"."LiteLLM_SpendLogs_session_id_idx""#,
        "Rebuilt"
    )]
    #[case::reindex_leftover(
        "LiteLLM_SpendLogs_session_id_idx_ccnew1",
        r#"DROP INDEX CONCURRENTLY IF EXISTS "public"."LiteLLM_SpendLogs_session_id_idx_ccnew1""#,
        "Dropped leftover"
    )]
    fn rebuilds_an_invalid_index_and_drops_a_reindex_leftover(
        #[case] name: &str,
        #[case] statement: &str,
        #[case] action: &str,
    ) {
        assert_eq!(index(name).repair(), (statement.to_owned(), action));
    }

    #[rstest]
    fn the_repair_lock_is_litellm_as_an_integer() {
        assert_eq!(REPAIR_LOCK, 0x006c_6974_656c_6c6d);
    }
}
