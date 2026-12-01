//! The connection capability a host gives the engine. A host only connects and runs what it is given, so the
//! migration protocol is written once, in this crate, for every host.

use std::future::Future;

use uuid::Uuid;

/// One result row. Every column the engine selects is text, and NULL is `None`.
pub type Row = Vec<Option<String>>;

/// One PostgreSQL connection that runs statements in the order it is called.
pub trait Session: Send {
    /// Runs one statement through the extended protocol, with every parameter sent as text.
    fn query(
        &mut self,
        sql: &str,
        params: &[Option<&str>],
    ) -> impl Future<Output = Result<Vec<Row>, DbError>> + Send;

    /// Runs one or more statements through the simple protocol and discards their rows.
    fn batch(&mut self, sql: &str) -> impl Future<Output = Result<(), DbError>> + Send;

    /// Prepares `sql` as one statement without running it. PostgreSQL refuses more than one statement here.
    fn prepare(&mut self, sql: &str) -> impl Future<Output = Result<(), DbError>> + Send;
}

/// Opens the two connections a deploy uses.
pub trait Connector: Sync {
    type Session: Session;

    /// The coordinator holds the migration lock and fences each attempt.
    fn coordinator(&self) -> impl Future<Output = Result<Self::Session, DbError>> + Send;

    /// The writer runs the migration SQL on the server the coordinator reached, started with `route`. A host behind
    /// a pooler that refuses startup options may start it without them, and the engine then guards the SQL itself.
    fn writer(
        &self,
        route: &WriterRoute,
    ) -> impl Future<Output = Result<Self::Session, DbError>> + Send;
}

/// A connector that can also reach the server's maintenance databases, to create the one it targets.
pub trait Maintenance: Connector {
    /// The database the coordinator and writer connect to.
    fn database(&self) -> &str;

    /// A session on `database` of the same server, with the same credentials.
    fn maintenance(
        &self,
        database: &str,
    ) -> impl Future<Output = Result<Self::Session, DbError>> + Send;
}

/// Startup settings that mark the writer's session. The unique search path lets the engine notice a pooler that
/// dropped them, and the application name lets the coordinator cancel the writer's statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriterRoute {
    pub application_name: String,
    pub search_path: String,
}

impl WriterRoute {
    pub(crate) fn new(schema: &str) -> Self {
        let application_name = format!("litellm_migration_{}", Uuid::new_v4().simple());
        Self {
            search_path: format!("{}, {}", identifier(schema), identifier(&application_name)),
            application_name,
        }
    }
}

pub(crate) fn identifier(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\"\""))
}

/// A failure a host reports for a statement or a connection attempt. `message` is the server's primary message,
/// or the client's own when the server reported nothing.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct DbError {
    pub sqlstate: Option<SqlState>,
    pub message: String,
}

/// The SQLSTATE codes the engine decides on.
#[derive(Clone, Debug, PartialEq, Eq, strum::EnumString, strum::Display)]
pub enum SqlState {
    #[strum(serialize = "54000")]
    ProgramLimitExceeded,
    #[strum(serialize = "57014")]
    QueryCanceled,
    #[strum(serialize = "55P03")]
    LockNotAvailable,
    #[strum(serialize = "40P01")]
    DeadlockDetected,
    #[strum(serialize = "25001")]
    ActiveSqlTransaction,
    #[strum(serialize = "2D000")]
    InvalidTransactionTermination,
    #[strum(serialize = "0A000")]
    FeatureNotSupported,
    #[strum(serialize = "3D000")]
    InvalidCatalogName,
    #[strum(serialize = "42501")]
    InsufficientPrivilege,
    #[strum(serialize = "42P04")]
    DuplicateDatabase,
    #[strum(serialize = "23505")]
    UniqueViolation,
    #[strum(default, transparent)]
    Other(String),
}

impl SqlState {
    /// Connection exceptions (class 08) and operator intervention such as a shutdown (57P).
    pub(crate) fn is_connection(&self) -> bool {
        matches!(self, Self::Other(code) if code.starts_with("08") || code.starts_with("57P"))
    }

    /// A lock timeout, a deadlock or a cancel leaves nothing applied and can be retried.
    pub(crate) fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::QueryCanceled | Self::LockNotAvailable | Self::DeadlockDetected
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::canceled("57014", SqlState::QueryCanceled)]
    #[case::unknown("42P01", SqlState::Other("42P01".into()))]
    fn round_trips_sqlstate_codes(#[case] code: &str, #[case] expected: SqlState) {
        assert_eq!(code.parse::<SqlState>().unwrap(), expected);
        assert_eq!(expected.to_string(), code);
    }

    #[rstest]
    #[case::connection_exception("08006", true)]
    #[case::admin_shutdown("57P01", true)]
    #[case::query_canceled("57014", false)]
    #[case::undefined_table("42P01", false)]
    fn classifies_connection_failures(#[case] code: &str, #[case] connection: bool) {
        assert_eq!(
            code.parse::<SqlState>().unwrap().is_connection(),
            connection
        );
    }

    #[rstest]
    #[case::canceled("57014", true)]
    #[case::lock_timeout("55P03", true)]
    #[case::deadlock("40P01", true)]
    #[case::syntax("42601", false)]
    fn classifies_retryable_failures(#[case] code: &str, #[case] retryable: bool) {
        assert_eq!(code.parse::<SqlState>().unwrap().is_retryable(), retryable);
    }

    #[rstest]
    fn quotes_identifiers() {
        assert_eq!(identifier(r#"we"ird"#), r#""we""ird""#);
    }
}
