//! The `_prisma_migrations` table existing installations already have. Rows keep Prisma's columns and the full
//! migration folder name, so Prisma, older LiteLLM builds and this engine read the same history.

use std::collections::BTreeSet;

use uuid::Uuid;

use crate::{
    Error, LedgerFault, MigrationSource, Row, Session,
    conn::Conn,
    deploy::Resolution,
    policy,
    session::identifier,
    source::{self, Script},
};

/// Written while an attempt's SQL may be running outside the attempt's own transaction.
pub const UNCONFIRMED_LOG: &str =
    "SQL migration may have committed independently. Verify its effects before resolving.";
/// Written when PostgreSQL proved the attempt's transaction rolled back.
pub const TRANSACTION_ROLLED_BACK_LOG: &str = "PostgreSQL rolled back the migration transaction.";

/// Extensions such as PostGIS create these tables in an otherwise empty schema.
const USER_TABLES: &str = "SELECT ''::text FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = $1::text AND c.relkind IN ('r', 'p') AND c.relname <> '_prisma_migrations'
    AND lower(c.relname) NOT IN ('spatial_ref_sys', 'geometry_columns', 'geography_columns', 'raster_columns',
    'raster_overviews') LIMIT 1";

/// The history table of one schema. Dynamic SQL only ever interpolates its quoted identifiers.
pub(crate) struct Ledger<'a> {
    pub schema: &'a str,
    pub table: String,
}

impl<'a> Ledger<'a> {
    pub(crate) fn new(schema: &'a str) -> Self {
        Self {
            schema,
            table: format!("{}.\"_prisma_migrations\"", identifier(schema)),
        }
    }

    /// Creates the table when it is missing. Without `baseline`, a schema with tables and no history is refused.
    async fn ensure<S: Session>(&self, conn: &mut Conn<S>, baseline: bool) -> Result<(), Error> {
        conn.batch("SET LOCAL row_security = off").await?;
        let exists = conn
            .exists(
                "SELECT ''::text WHERE to_regclass($1::text) IS NOT NULL",
                &[Some(&self.table)],
            )
            .await?;
        if exists
            && conn
                .exists(&format!("SELECT ''::text FROM {} LIMIT 1", self.table), &[])
                .await?
        {
            return Ok(());
        }
        if !baseline && conn.exists(USER_TABLES, &[Some(self.schema)]).await? {
            return Err(Error::ExistingSchema {
                schema: self.schema.to_owned(),
            });
        }
        if exists {
            return Ok(());
        }
        let schema_exists = conn
            .exists(
                "SELECT ''::text FROM pg_namespace WHERE nspname = $1::text",
                &[Some(self.schema)],
            )
            .await?;
        if !schema_exists {
            conn.batch(&format!("CREATE SCHEMA {}", identifier(self.schema)))
                .await?;
        }
        conn.batch(&format!(
            "CREATE TABLE {} (id varchar(36) PRIMARY KEY NOT NULL, checksum varchar(64) NOT NULL,
            finished_at timestamptz, migration_name varchar(255) NOT NULL, logs text, rolled_back_at timestamptz,
            started_at timestamptz NOT NULL DEFAULT now(), applied_steps_count integer NOT NULL DEFAULT 0)",
            self.table
        ))
        .await?;
        Ok(())
    }

    async fn finished<S: Session>(&self, conn: &mut Conn<S>) -> Result<Vec<[String; 2]>, Error> {
        let rows = conn
            .query(
                &format!(
                    "SELECT migration_name, checksum FROM {}
                    WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL",
                    self.table
                ),
                &[],
            )
            .await?;
        Ok(rows
            .into_iter()
            .map(fields::<2>)
            .collect::<Result<Vec<_>, _>>()?)
    }

    /// The scripts a deploy would apply, read without writing anything, or `None` when the schema has tables but
    /// no history and needs a baseline first.
    pub(crate) async fn read_pending<S: Session>(
        &self,
        conn: &mut Conn<S>,
        source: &impl MigrationSource,
    ) -> Result<Option<Vec<Script>>, Error> {
        let names = source.names()?;
        conn.batch("BEGIN READ ONLY; SET LOCAL row_security = off")
            .await?;
        let exists = conn
            .exists(
                "SELECT ''::text WHERE to_regclass($1::text) IS NOT NULL",
                &[Some(&self.table)],
            )
            .await?;
        let populated = exists
            && conn
                .exists(&format!("SELECT ''::text FROM {} LIMIT 1", self.table), &[])
                .await?;
        if !populated && conn.exists(USER_TABLES, &[Some(self.schema)]).await? {
            conn.batch("ROLLBACK").await?;
            return Ok(None);
        }
        let finished = match populated {
            true => self.finished(conn).await?,
            false => Vec::new(),
        };
        conn.batch("ROLLBACK").await?;
        pending(source, &names, finished).map(Some)
    }

    /// The scripts to apply in name order, after checking that history has no unfinished attempt and that every
    /// finished migration's file still holds the SQL history recorded.
    pub(crate) async fn plan<S: Session>(
        &self,
        conn: &mut Conn<S>,
        source: &impl MigrationSource,
    ) -> Result<Vec<Script>, Error> {
        let names = source.names()?;
        conn.batch("BEGIN").await?;
        self.ensure(conn, false).await?;
        let unfinished = conn
            .query(
                &format!(
                    "SELECT migration_name,
                    to_char(started_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS.US') || '+00:00',
                    coalesce(logs, '') FROM {} WHERE finished_at IS NULL AND rolled_back_at IS NULL
                    ORDER BY started_at LIMIT 1",
                    self.table
                ),
                &[],
            )
            .await?;
        if let Some(row) = unfinished.into_iter().next() {
            let [name, started_at, logs] = fields(row)?;
            return Err(Error::Unfinished {
                name,
                started_at,
                logs,
            });
        }
        let finished = self.finished(conn).await?;
        let scripts = pending(source, &names, finished)?;
        conn.batch("COMMIT").await?;
        Ok(scripts)
    }

    /// Records an operator's resolution on the coordinator, inside its lock transaction. `attempt` limits a roll
    /// back to the attempt that started at that time and is proven not to have applied.
    pub(crate) async fn resolve<S: Session>(
        &self,
        conn: &mut Conn<S>,
        source: &impl MigrationSource,
        name: &str,
        resolution: Resolution,
        attempt: Option<&str>,
    ) -> Result<(), Error> {
        let script = match resolution {
            Resolution::Applied => Some(source::script(source, name)?),
            Resolution::RolledBack => None,
        };
        conn.batch("SET LOCAL row_security = off").await?;
        if script.is_some() {
            self.ensure(conn, true).await?;
            let finished = format!(
                "SELECT ''::text FROM {} WHERE migration_name = $1::text AND finished_at IS NOT NULL
                AND rolled_back_at IS NULL LIMIT 1",
                self.table
            );
            if conn.exists(&finished, &[Some(name)]).await? {
                return Ok(());
            }
        }
        let rolled_back = conn
            .exists(
                &format!(
                    "UPDATE {} SET rolled_back_at = now() WHERE migration_name = $1::text
                    AND finished_at IS NULL AND rolled_back_at IS NULL AND ($2::text IS NULL OR
                    (started_at = $2::text::timestamptz AND applied_steps_count = 0
                    AND NOT starts_with(coalesce(logs, ''), $3::text)))
                    RETURNING ''::text",
                    self.table
                ),
                &[Some(name), attempt, Some(UNCONFIRMED_LOG)],
            )
            .await?;
        match script {
            Some(script) => {
                let insert = format!(
                    "INSERT INTO {} (id, checksum, migration_name, finished_at)
                    VALUES ($1::text, $2::text, $3::text, now()) RETURNING ''::text",
                    self.table
                );
                let id = Uuid::new_v4().to_string();
                let params = [Some(id.as_str()), Some(&script.checksum), Some(name)];
                if !conn.exists(&insert, &params).await? {
                    return Err(LedgerFault::ResolutionNotRecorded.into());
                }
            }
            None if !rolled_back && attempt.is_none() => {
                return Err(LedgerFault::NothingToRollBack.into());
            }
            None => {}
        }
        Ok(())
    }
}

/// The bundled scripts history has not finished, after checking that every finished migration's file still holds
/// the SQL history recorded.
fn pending(
    source: &impl MigrationSource,
    names: &BTreeSet<String>,
    finished: Vec<[String; 2]>,
) -> Result<Vec<Script>, Error> {
    for [name, checksum] in finished.iter().filter(|[name, _]| names.contains(name)) {
        source::verify(source, name, checksum)?;
    }
    let bundled: Vec<String> = names.iter().cloned().collect();
    let applied: Vec<String> = finished.into_iter().map(|[name, _]| name).collect();
    policy::pending_names(&bundled, &applied)
        .iter()
        .map(|name| source::script(source, name))
        .collect()
}

/// The text values of a row with exactly `N` non-NULL columns.
pub(crate) fn fields<const N: usize>(row: Row) -> Result<[String; N], LedgerFault> {
    row.into_iter()
        .collect::<Option<Vec<_>>>()
        .and_then(|values| values.try_into().ok())
        .ok_or(LedgerFault::MalformedRow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    fn quotes_the_schema_in_the_table_name() {
        assert_eq!(
            Ledger::new(r#"my"schema"#).table,
            r#""my""schema"."_prisma_migrations""#
        );
    }

    #[rstest]
    #[case::complete(vec![Some("a".into()), Some("b".into())], Ok(["a".to_owned(), "b".to_owned()]))]
    #[case::null(vec![Some("a".into()), None], Err(LedgerFault::MalformedRow))]
    #[case::short(vec![Some("a".into())], Err(LedgerFault::MalformedRow))]
    fn reads_rows_of_exactly_n_values(
        #[case] row: Row,
        #[case] expected: Result<[String; 2], LedgerFault>,
    ) {
        assert_eq!(fields::<2>(row), expected);
    }
}
