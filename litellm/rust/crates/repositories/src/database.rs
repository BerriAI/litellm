//! The pools, metrics sink and per-operation deadline every repository runs its queries through.

mod interactive;

use interactive::Scope;
pub use interactive::TransactionMode;
use std::{sync::Arc, time::Duration};

use litellm_db::{Call, Checkout, ErrorKind, Observer, Pools, Statements};
use sqlx::{Connection, PgConnection, Postgres};

/// Which side of the database a read goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub enum Side {
    /// The read replica when one is configured, else the writer.
    Read,
    PreferWriter,
    /// The writer alone, for reads that must see the latest commit. Fails while the writer is down rather
    /// than reading a replica that may lag.
    Writer,
}

/// What every repository needs to run a query: the pools, where to report each operation, the per-operation
/// deadline, and whether statements are prepared under a name.
#[derive(Clone)]
pub struct Database {
    pools: Pools,
    events: Arc<dyn Observer>,
    socket_timeout: Option<Duration>,
    names_statements: bool,
    scope: Option<Arc<Scope>>,
}

impl Database {
    pub fn new(
        pools: Pools,
        events: Arc<dyn Observer>,
        socket_timeout: Option<Duration>,
        names_statements: bool,
    ) -> Self {
        Self {
            pools,
            events,
            socket_timeout,
            names_statements,
            scope: None,
        }
    }

    /// Runs `operation` as one reported operation under the socket deadline. An error that calls for fresh
    /// connections, such as a writer that became read-only after a failover, recycles the pools; after a stale
    /// prepared plan the operation runs once more, on the fresh connections.
    pub(crate) async fn run<T, F, Fut>(
        &self,
        call: Call,
        operation: F,
    ) -> Result<T, litellm_db::Error>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<T, litellm_db::Error>>,
    {
        litellm_db::observe(
            self.events.as_ref(),
            call,
            litellm_db::within(self.socket_timeout, async {
                match operation().await {
                    Err(error) if self.pools.recycle_after(&error) => {
                        if error.kind() == ErrorKind::StalePlan && self.scope.is_none() {
                            operation().await
                        } else {
                            Err(error)
                        }
                    }
                    result => result,
                }
            }),
        )
        .await
    }

    pub(crate) async fn set_lock_timeout(&self, timeout_ms: i32) -> Result<(), litellm_db::Error> {
        self.apply_settings(async |tx| {
            set_local(tx, format!("SET LOCAL lock_timeout = {timeout_ms}")).await
        })
        .await
    }

    pub(crate) async fn query<T>(
        &self,
        side: Side,
        default: DefaultSchema,
        step: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        if let Some(scope) = &self.scope {
            return scope
                .with(default, async |tx| step(tx.executor()).await)
                .await;
        }
        self.open_session(side).await?.query(default, step).await
    }

    pub(crate) async fn recoverable_query<T>(
        &self,
        side: Side,
        default: DefaultSchema,
        step: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        let Some(scope) = &self.scope else {
            return self.query(side, default, step).await;
        };
        scope
            .with(default, async |tx| {
                let mut savepoint = sqlx::Connection::begin(&mut *tx.inner).await?;
                let result = step(Statements::new(&mut *savepoint, tx.named)).await;
                if result.is_err() {
                    savepoint.rollback().await?;
                } else {
                    savepoint.commit().await?;
                }
                Ok(result)
            })
            .await?
    }

    /// Runs `steps` in one transaction on the writer. It commits when they return `Ok` and rolls back when they
    /// fail or the operation is dropped, so the second attempt `run` makes on a stale plan starts from nothing.
    pub(crate) async fn transaction<T>(
        &self,
        steps: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        self.transaction_in(DefaultSchema::Public, steps).await
    }

    pub(crate) async fn transaction_in<T>(
        &self,
        default: DefaultSchema,
        steps: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        if let Some(scope) = &self.scope {
            return scope.with(default, steps).await;
        }
        let mut session = self.open_session(Side::Writer).await?;
        session.transaction(default, steps).await
    }

    /// A connection from `side` for the queries of one operation.
    pub(crate) async fn open_session(&self, side: Side) -> Result<Session<'_>, litellm_db::Error> {
        self.ensure_unbound()?;
        let connection = match side {
            Side::Read => self.pools.read().await?,
            Side::Writer => self.pools.writer_only().await?,
            Side::PreferWriter => self.pools.read_after_write().await?,
        };
        Ok(Session::new(connection, self.names_statements))
    }

    /// A connection from the writer, or from the read replica while the writer is marked down, for a read that must
    /// see the latest commit yet keep working through a writer outage, as Python's `WriterPinnedClient` does.
    pub(crate) async fn writer_preferred_session(&self) -> Result<Session<'_>, litellm_db::Error> {
        self.open_session(Side::PreferWriter).await
    }
}

/// One checked-out connection for the queries of a single repository operation.
pub(crate) struct Session<'a> {
    checkout: Checkout<'a>,
    named: bool,
}

#[derive(Clone, Copy, strum::VariantArray)]
pub(crate) enum DefaultSchema {
    Public,
    SearchPath,
}

impl<'a> Session<'a> {
    pub(crate) fn new(checkout: Checkout<'a>, named: bool) -> Self {
        Self { checkout, named }
    }

    pub(crate) async fn query<T>(
        &mut self,
        default: DefaultSchema,
        step: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        self.transaction(default, async |tx| step(tx.executor()).await)
            .await
    }

    pub(crate) async fn transaction<T>(
        &mut self,
        default: DefaultSchema,
        steps: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        let schema = self.checkout.schema.or(match default {
            DefaultSchema::Public => Some("public"),
            DefaultSchema::SearchPath => None,
        });
        in_transaction(&mut self.checkout.connection, self.named, schema, steps).await
    }
}

/// Where the steps of one operation take their connection: a session per step from the database, one after the
/// other so an operation never holds two, or a single transaction in tests.
pub(crate) trait Connections {
    async fn with<T>(
        &mut self,
        side: Side,
        step: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error>;
}

impl Connections for &Database {
    async fn with<T>(
        &mut self,
        side: Side,
        step: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        self.query(side, DefaultSchema::Public, step).await
    }
}

/// One open transaction. Every step of the operation runs on it, whichever side the step asks for.
pub(crate) struct Transaction<'c> {
    inner: sqlx::Transaction<'c, Postgres>,
    named: bool,
}

impl Transaction<'_> {
    pub(crate) async fn copy_in(
        &mut self,
        query: impl sqlx::Execute<'static, Postgres>,
    ) -> Result<sqlx::postgres::PgCopyIn<&mut PgConnection>, litellm_db::Error> {
        Ok(self.inner.copy_in_raw(query.sql().as_str()).await?)
    }

    pub(crate) async fn set_partition_args(&mut self, args: &str) -> Result<(), litellm_db::Error> {
        set_local(
            self,
            format!(
                "SET LOCAL litellm.retention_partition = '{}'",
                hex::encode(args)
            ),
        )
        .await
    }

    pub(crate) fn executor(&mut self) -> Statements<&mut PgConnection> {
        Statements::new(&mut *self.inner, self.named)
    }
}

impl Connections for Transaction<'_> {
    async fn with<T>(
        &mut self,
        _side: Side,
        step: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        step(self.executor()).await
    }
}

/// `SET LOCAL` rather than `set_config(..., true)`, which pins the connection behind AWS RDS Proxy.
fn search_path_statement(schema: &str) -> String {
    format!(
        r#"SET LOCAL search_path TO "{}""#,
        schema.replace('"', r#""""#)
    )
}

async fn set_local(
    transaction: &mut Transaction<'_>,
    statement: String,
) -> Result<(), litellm_db::Error> {
    #[expect(
        clippy::disallowed_methods,
        reason = "A session setting is independent of the migrated tables"
    )]
    sqlx::query(sqlx::AssertSqlSafe(statement))
        .execute(transaction.executor())
        .await?;
    Ok(())
}

/// Runs `steps` in a transaction opened on `connection`, committed only when they return `Ok`.
async fn in_transaction<T>(
    connection: &mut PgConnection,
    named: bool,
    schema: Option<&str>,
    steps: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, litellm_db::Error>,
) -> Result<T, litellm_db::Error> {
    let (inner, pending_schema) = match schema {
        Some("public") if !connection.is_in_transaction() => (
            connection
                .begin_with(r#"BEGIN; SET LOCAL search_path TO "public""#)
                .await?,
            None,
        ),
        _ => (connection.begin().await?, schema),
    };
    let mut transaction = Transaction { inner, named };
    if let Some(schema) = pending_schema {
        set_local(&mut transaction, search_path_statement(schema)).await?;
    }
    let outcome = steps(&mut transaction).await?;
    transaction.inner.commit().await?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use litellm_db::Statements;
    use rstest::rstest;
    use sqlx::{PgConnection, PgPool};

    use super::{Connections, Side, in_transaction};
    use crate::test_support::database_pool;

    async fn session_limits(
        db: &super::Database,
    ) -> Result<(i32, i32, i32, i32), litellm_db::Error> {
        use sqlx::{Executor, Row};
        db.transaction_in(super::DefaultSchema::SearchPath, async |tx| {
            let row = tx.inner.fetch_one(
                "SELECT pg_backend_pid(), (SELECT setting::int FROM pg_settings WHERE name = 'lock_timeout'),
                 (SELECT setting::int FROM pg_settings WHERE name = 'work_mem'),
                 (SELECT setting::int FROM pg_settings WHERE name = 'max_parallel_workers_per_gather')"
            ).await?;
            Ok((row.try_get(0)?, row.try_get(1)?, row.try_get(2)?, row.try_get(3)?))
        }).await
    }

    #[rstest]
    #[tokio::test]
    async fn rollup_and_alert_limits_work_without_set_config_and_expire_at_commit()
    -> Result<(), Box<dyn StdError>> {
        use crate::{PerformanceAlertStateRepository, SpendLogDeliveryRepository, TransactionMode};
        use sqlx::Executor;
        use std::time::Duration;

        let postgres = litellm_db_testing::MigratedPostgres::start().await?;
        postgres
            .pool()
            .execute(
                "REVOKE EXECUTE ON FUNCTION pg_catalog.set_config(text, text, boolean) FROM PUBLIC",
            )
            .await?;
        let db = crate::test_support::connected_database(postgres.url(), 1).await?;
        let initial = session_limits(&db).await?;
        let active = db
            .begin_interactive(
                TransactionMode::Write,
                Duration::from_secs(5),
                Duration::from_secs(10),
                None,
                None,
            )
            .await?;
        active
            .transaction_in(super::DefaultSchema::SearchPath, async |tx| {
                tx.inner.execute("SET LOCAL ROLE pg_monitor").await?;
                Ok(())
            })
            .await?;
        SpendLogDeliveryRepository::new(active.clone())
            .limit_rollup_lock_wait(37)
            .await?;
        PerformanceAlertStateRepository::new(active.clone())
            .limit_scan_resources()
            .await?;
        assert_eq!(session_limits(&active).await?, (initial.0, 37, 1024, 0));
        active.finish_interactive(true).await?;
        assert_eq!(session_limits(&db).await?, initial);
        assert!(
            SpendLogDeliveryRepository::new(db.clone())
                .limit_rollup_lock_wait(37)
                .await
                .is_err()
        );
        assert!(
            PerformanceAlertStateRepository::new(db)
                .limit_scan_resources()
                .await
                .is_err()
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn an_unqualified_query_keeps_the_search_path_its_session_set(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        use sqlx::{Executor, Row};
        let pool = database_pool?;
        let mut connection = pool.acquire().await?;
        connection
            .execute("SET search_path TO pg_catalog, public")
            .await?;
        let path = in_transaction(&mut connection, false, None, async |transaction| {
            Ok(transaction
                .inner
                .fetch_one("SHOW search_path")
                .await?
                .try_get::<String, _>(0)?)
        })
        .await?;
        assert_eq!(path, "pg_catalog, public");
        Ok(())
    }

    #[rstest]
    #[case::commit(false)]
    #[case::rollback(true)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_public_query_restores_the_borrowed_connections_schema(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] fail: bool,
    ) -> Result<(), Box<dyn StdError>> {
        use sqlx::{Executor, Row};
        let pool = database_pool?;
        let mut connection = pool.acquire().await?;
        connection.execute("SET search_path TO pg_catalog").await?;
        let result = in_transaction(&mut connection, false, Some("public"), async |tx| {
            let row = tx.inner.fetch_one("SELECT current_schema()::text").await?;
            assert_eq!(row.try_get::<String, _>(0)?, "public");
            if fail {
                return Err(sqlx::Error::RowNotFound.into());
            }
            Ok(())
        })
        .await;
        assert_eq!(result.is_err(), fail);
        let restored = connection
            .fetch_one("SELECT current_schema()::text")
            .await?;
        assert_eq!(restored.try_get::<String, _>(0)?, "pg_catalog");
        Ok(())
    }

    #[rstest]
    #[case::plain("tenant")]
    #[case::mixed_case_with_a_space("Other Schema")]
    #[case::keyword("select")]
    #[case::double_quote(r#"ten"ant"#)]
    #[case::statement_break(r#"x"; DROP SCHEMA public; --"#)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_transaction_reads_the_named_schema_without_calling_set_config(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] schema: &str,
    ) -> Result<(), Box<dyn StdError>> {
        use sqlx::{Executor, Row};
        let pool = database_pool?;
        let mut outer = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "A scratch schema is not migrated"
        )]
        let create: String = sqlx::query_scalar("SELECT format('CREATE SCHEMA %I', $1::text)")
            .bind(schema)
            .fetch_one(&mut *outer)
            .await?;
        outer.execute(sqlx::AssertSqlSafe(create)).await?;

        let current = in_transaction(&mut outer, true, Some(schema), async |transaction| {
            Ok(transaction
                .inner
                .fetch_one("SELECT current_schema()::text")
                .await?
                .try_get::<String, _>(0)?)
        })
        .await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "pg_prepared_statements is not part of the compile-checked schema"
        )]
        let pinning: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM pg_prepared_statements WHERE statement LIKE '%set_config(%' AND statement NOT LIKE '%pg_prepared_statements%'",
        )
        .fetch_one(&mut *outer)
        .await?;

        assert_eq!(current, schema);
        assert_eq!(pinning, 0);
        Ok(())
    }

    async fn insert_marker(
        db: Statements<&mut PgConnection>,
        budget_id: &str,
    ) -> Result<(), litellm_db::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(
            r#"INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES ($1, 'db-query-test', 'db-query-test')"#,
        )
        .bind(budget_id)
        .execute(db)
        .await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_transaction_keeps_the_writes_of_steps_that_succeed_and_drops_those_of_steps_that_fail(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut outer = pool.begin().await?;

        in_transaction(&mut outer, false, None, async |transaction| {
            transaction
                .with(Side::Writer, async |db| {
                    insert_marker(db, "transaction-kept").await
                })
                .await
        })
        .await?;
        let failed = in_transaction(&mut outer, false, None, async |transaction| {
            transaction
                .with(Side::Writer, async |db| {
                    insert_marker(db, "transaction-dropped").await
                })
                .await?;
            Err::<(), _>(sqlx::Error::RowNotFound.into())
        })
        .await;

        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        let stored: Vec<String> = sqlx::query_scalar(
            r#"SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id LIKE 'transaction-%' ORDER BY budget_id"#,
        )
        .fetch_all(&mut *outer)
        .await?;
        assert!(failed.is_err());
        assert_eq!(stored, ["transaction-kept"]);
        Ok(())
    }
}
