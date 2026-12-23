//! The pools, metrics sink and per-operation deadline every repository runs its queries through.

use std::{sync::Arc, time::Duration};

use litellm_db::{Call, Checkout, ErrorKind, Observer, Pools, Statements};
use sqlx::{PgConnection, Postgres};

/// Which side of the database a read goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The read replica when one is configured, else the writer.
    Read,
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
                        if error.kind() == ErrorKind::StalePlan {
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

    pub(crate) async fn query<T>(
        &self,
        side: Side,
        default: DefaultSchema,
        step: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        self.open_session(side).await?.query(default, step).await
    }

    /// [`Session::read_on_search_path`] on a connection from `side`.
    pub(crate) async fn read_on_search_path<T>(
        &self,
        side: Side,
        read: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        self.open_session(side)
            .await?
            .read_on_search_path(read)
            .await
    }

    /// Runs `steps` in one transaction on the writer. It commits when they return `Ok` and rolls back when they
    /// fail or the operation is dropped, so the second attempt `run` makes on a stale plan starts from nothing.
    pub(crate) async fn transaction<T>(
        &self,
        steps: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        let mut session = self.open_session(Side::Writer).await?;
        session.transaction(DefaultSchema::Public, steps).await
    }

    /// A connection from `side` for the queries of one operation.
    pub(crate) async fn open_session(&self, side: Side) -> Result<Session<'_>, litellm_db::Error> {
        let connection = match side {
            Side::Read => self.pools.read().await?,
            Side::Writer => self.pools.writer_only().await?,
        };
        Ok(Session::new(connection, self.names_statements))
    }

    /// A connection from the writer, or from the read replica while the writer is marked down, for a read that must
    /// see the latest commit yet keep working through a writer outage, as Python's `WriterPinnedClient` does.
    pub(crate) async fn writer_preferred_session(&self) -> Result<Session<'_>, litellm_db::Error> {
        Ok(Session::new(
            self.pools.read_after_write().await?,
            self.names_statements,
        ))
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

    /// Runs the one unqualified SELECT in `read`. It goes out without BEGIN and COMMIT unless the URL names a schema,
    /// which is set per transaction, or statements are unnamed, which a transaction pooler could split.
    pub(crate) async fn read_on_search_path<T>(
        &mut self,
        read: impl for<'e> AsyncFnOnce(Statements<&'e mut PgConnection>) -> Result<T, litellm_db::Error>,
    ) -> Result<T, litellm_db::Error> {
        if self.named && self.checkout.schema.is_none() {
            return read(Statements::new(&mut *self.checkout.connection, true)).await;
        }
        self.query(DefaultSchema::SearchPath, read).await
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

/// Runs `steps` in a transaction opened on `connection`, committed only when they return `Ok`.
async fn in_transaction<T>(
    connection: &mut PgConnection,
    named: bool,
    schema: Option<&str>,
    steps: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, litellm_db::Error>,
) -> Result<T, litellm_db::Error> {
    let mut transaction = Transaction {
        inner: sqlx::Connection::begin(connection).await?,
        named,
    };
    if let Some(schema) = schema {
        #[expect(
            clippy::disallowed_methods,
            reason = "A session setting is independent of the migrated tables"
        )]
        sqlx::query(sqlx::AssertSqlSafe(search_path_statement(schema)))
            .execute(transaction.executor())
            .await?;
    }
    let outcome = steps(&mut transaction).await?;
    transaction.inner.commit().await?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use litellm_db::{Checkout, Statements};
    use rstest::rstest;
    use sqlx::{PgConnection, PgPool};

    use super::{Connections, Session, Side, in_transaction};
    use crate::test_support::database_pool;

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
    #[case::named_statements(true, None, "pg_catalog, public")]
    #[case::unnamed_statements(false, None, "pg_catalog, public")]
    #[case::a_schema_in_the_url(true, Some("tenant"), "tenant")]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_search_path_read_looks_in_the_schema_its_url_names_or_else_its_session(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] named: bool,
        #[case] schema: Option<&'static str>,
        #[case] expected: &str,
    ) -> Result<(), Box<dyn StdError>> {
        use sqlx::{Executor, Row};
        let mut connection = database_pool?.acquire().await?;
        connection
            .execute("SET search_path TO pg_catalog, public")
            .await?;
        let mut checkout = Checkout::unpooled(connection);
        checkout.schema = schema;
        let path = Session::new(checkout, named)
            .read_on_search_path(async |db| {
                Ok(db
                    .fetch_one("SHOW search_path")
                    .await?
                    .try_get::<String, _>(0)?)
            })
            .await?;
        assert_eq!(path, expected);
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
