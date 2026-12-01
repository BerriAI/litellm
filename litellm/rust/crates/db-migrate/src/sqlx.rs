//! The production transport: one SQLx connection per session. SQLx speaks the wire protocol itself, so a setting
//! only libpq would enforce is refused before connecting, see `settings`.

use litellm_error::Report;
use sqlx::{
    AssertSqlSafe, Connection, Executor, PgConnection, Row as _, SqlSafeStr,
    postgres::PgConnectOptions,
};

use crate::{Connector, DbError, Maintenance, Row, Session, WriterRoute};

/// Opens sessions with the connect options a host resolved, such as `litellm_db::Endpoint::connect_options`.
#[derive(Clone, Debug)]
pub struct SqlxConnector {
    options: PgConnectOptions,
}

impl SqlxConnector {
    pub fn new(options: PgConnectOptions) -> Self {
        Self { options }
    }
}

impl Connector for SqlxConnector {
    type Session = SqlxSession;

    async fn coordinator(&self) -> Result<SqlxSession, DbError> {
        connect(&self.options).await
    }

    async fn writer(&self, route: &WriterRoute) -> Result<SqlxSession, DbError> {
        let options = self
            .options
            .clone()
            .application_name(&route.application_name)
            .options([("search_path", route.search_path.as_str())]);
        connect(&options).await
    }
}

impl Maintenance for SqlxConnector {
    fn database(&self) -> &str {
        self.options
            .get_database()
            .unwrap_or_else(|| self.options.get_username())
    }

    async fn maintenance(&self, database: &str) -> Result<SqlxSession, DbError> {
        connect(&self.options.clone().database(database)).await
    }
}

async fn connect(options: &PgConnectOptions) -> Result<SqlxSession, DbError> {
    PgConnection::connect_with(options)
        .await
        .map(SqlxSession)
        .map_err(db_error)
}

/// One SQLx connection running the engine's statements.
#[derive(Debug)]
pub struct SqlxSession(PgConnection);

impl Session for SqlxSession {
    async fn query(&mut self, sql: &str, params: &[Option<&str>]) -> Result<Vec<Row>, DbError> {
        #[expect(
            clippy::disallowed_methods,
            reason = "the migration engine owns this SQL and binds every value"
        )]
        let query = sqlx::query(AssertSqlSafe(sql));
        let rows = params
            .iter()
            .fold(query, |query, param| query.bind(*param))
            .fetch_all(&mut self.0)
            .await
            .map_err(db_error)?;
        rows.iter()
            .map(|row| (0..row.len()).map(|column| row.try_get(column)).collect())
            .collect::<Result<_, _>>()
            .map_err(db_error)
    }

    async fn batch(&mut self, sql: &str) -> Result<(), DbError> {
        #[expect(
            clippy::disallowed_methods,
            reason = "migration files and the engine's statements run as written"
        )]
        let batch = sqlx::raw_sql(AssertSqlSafe(sql));
        batch.execute(&mut self.0).await.map(drop).map_err(db_error)
    }

    async fn prepare(&mut self, sql: &str) -> Result<(), DbError> {
        (&mut self.0)
            .prepare(AssertSqlSafe(sql).into_sql_str())
            .await
            .map(drop)
            .map_err(db_error)
    }
}

fn db_error(error: sqlx::Error) -> DbError {
    match error.as_database_error() {
        Some(database) => DbError {
            sqlstate: database.code().and_then(|code| code.parse().ok()),
            message: database.message().to_owned(),
        },
        None => DbError {
            sqlstate: None,
            message: Report::new(&error).to_string(),
        },
    }
}
