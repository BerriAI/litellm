//! The pools, metrics sink and per-operation deadline every repository runs its queries through.

use std::{sync::Arc, time::Duration};

use litellm_db::{Call, Checkout, ErrorKind, Observer, Pools, Schema, Statements};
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

/// Where an operation's unqualified table names resolve when the endpoint pins no schema.
#[derive(Clone, Copy, Debug, strum::VariantArray)]
pub(crate) enum DefaultSchema {
    /// `public`, where Prisma qualifies a model operation.
    Public,
    /// Whatever the connection's own search path lists, as Prisma's raw queries do behind `pgbouncer=true`.
    SearchPath,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SearchPath<'a> {
    Local(&'a str),
    IfSessionRetained(&'a str),
}

impl DefaultSchema {
    fn search_path(self, schema: &Schema) -> Option<SearchPath<'_>> {
        match (schema, self) {
            (Schema::Unpinned, Self::Public) => Some(SearchPath::Local(Schema::DEFAULT)),
            (Schema::Unpinned, Self::SearchPath) => None,
            (Schema::Pinned(name), _) | (Schema::Session(name), Self::Public) => {
                Some(SearchPath::Local(name))
            }
            (Schema::Session(name), Self::SearchPath) => Some(SearchPath::IfSessionRetained(name)),
        }
    }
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
        let search_path = match default.search_path(self.checkout.schema) {
            None => None,
            Some(SearchPath::Local(name)) => Some(name),
            Some(SearchPath::IfSessionRetained(name)) => {
                let retained = self
                    .checkout
                    .session_retained
                    .get_or_try_init(|| retains_session_settings(&mut self.checkout.connection))
                    .await?;
                retained.then_some(name)
            }
        };
        in_transaction(
            &mut self.checkout.connection,
            self.named,
            search_path,
            steps,
        )
        .await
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

// Probe once per pool so a retry cannot switch from the URL schema to the role path on a backend hop.
// Both commands use the simple protocol. A real session SET of search_path would leak across clients.
async fn retains_session_settings(connection: &mut PgConnection) -> Result<bool, sqlx::Error> {
    use sqlx::{Executor, Row};
    connection
        .execute("SET litellm.schema_session = 'on'")
        .await?;
    let row = connection
        .fetch_one("SELECT pg_catalog.current_setting('litellm.schema_session', true)")
        .await?;
    Ok(row.try_get::<Option<&str>, _>(0)? == Some("on"))
}

/// Runs `steps` in a transaction opened on `connection`, committed only when they return `Ok`.
async fn in_transaction<T>(
    connection: &mut PgConnection,
    named: bool,
    search_path: Option<&str>,
    steps: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, litellm_db::Error>,
) -> Result<T, litellm_db::Error> {
    let mut transaction = Transaction {
        inner: sqlx::Connection::begin(connection).await?,
        named,
    };
    if let Some(schema) = search_path {
        #[expect(
            clippy::disallowed_methods,
            reason = "A session setting is independent of the migrated tables"
        )]
        sqlx::query(
            "SELECT pg_catalog.set_config('search_path', pg_catalog.quote_ident($1), true)",
        )
        .bind(schema)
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

    use litellm_db::{Schema, Statements};
    use rstest::rstest;
    use sqlx::{PgConnection, PgPool};

    use super::{Connections, DefaultSchema, SearchPath, Side, in_transaction};
    use crate::test_support::database_pool;

    #[rstest]
    #[case::a_model_operation_with_nothing_pinned(
        Schema::Unpinned,
        DefaultSchema::Public,
        Some(SearchPath::Local("public"))
    )]
    #[case::a_raw_query_with_nothing_pinned(Schema::Unpinned, DefaultSchema::SearchPath, None)]
    #[case::a_model_operation_under_a_pinned_public(
        Schema::Pinned("public".to_owned()),
        DefaultSchema::Public,
        Some(SearchPath::Local("public"))
    )]
    #[case::a_raw_query_under_a_pinned_public(
        Schema::Pinned("public".to_owned()),
        DefaultSchema::SearchPath,
        Some(SearchPath::Local("public"))
    )]
    #[case::a_model_operation_under_a_pinned_custom_schema(
        Schema::Pinned("foo".to_owned()),
        DefaultSchema::Public,
        Some(SearchPath::Local("foo"))
    )]
    #[case::a_raw_query_under_a_pinned_custom_schema(
        Schema::Pinned("foo".to_owned()),
        DefaultSchema::SearchPath,
        Some(SearchPath::Local("foo"))
    )]
    #[case::a_model_uses_the_url_even_if_the_pool_resets(
        Schema::Session("tenant".into()),
        DefaultSchema::Public,
        Some(SearchPath::Local("tenant"))
    )]
    #[case::a_raw_query_follows_the_session(
        Schema::Session("tenant".into()),
        DefaultSchema::SearchPath,
        Some(SearchPath::IfSessionRetained("tenant"))
    )]
    fn a_transaction_sets_the_search_path_the_endpoint_and_the_operation_call_for(
        #[case] schema: Schema,
        #[case] default: DefaultSchema,
        #[case] search_path: Option<SearchPath<'_>>,
    ) {
        assert_eq!(default.search_path(&schema), search_path);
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
