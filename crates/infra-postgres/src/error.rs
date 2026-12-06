//! Errors shared by the PostgreSQL adapters.

/// A value read from or destined for PostgreSQL that has no Rust representation, or a failed
/// statement of an adapter function that has no error type of its own.
#[derive(Debug, thiserror::Error)]
pub enum DbError {
    /// Epoch microseconds outside the range `jiff::Timestamp` can represent.
    #[error("timestamp {0} microseconds since epoch is out of range")]
    TimestampOutOfRange(i64),
    /// A duration with more microseconds than a `bigint` holds.
    #[error("duration {0:?} is out of range")]
    DurationOutOfRange(std::time::Duration),
    /// An integer outside the range of its column type (`bigint`, `integer`) or of its Rust type.
    #[error("{0} is out of range")]
    IntegerOutOfRange(&'static str),
    /// A stored value that does not parse into its domain type.
    #[error("unreadable {column} value `{value}`")]
    Unreadable { column: &'static str, value: String },
    /// A partition the drop function would act on has a name outside the naming rule of its
    /// table; nothing was dropped.
    #[error("{count} partition(s) of {table} have a name outside the naming rule")]
    PartitionName { table: &'static str, count: i64 },
    /// A statement failed.
    #[error("database error: {0}")]
    Query(#[from] sqlx::Error),
}

impl DbError {
    /// Whether a statement gave up waiting for a lock under `lock_timeout` (SQLSTATE 55P03
    /// `lock_not_available`): the lock holder was busy, the database is not unwell.
    pub fn is_lock_timeout(&self) -> bool {
        match self {
            DbError::Query(sqlx::Error::Database(db)) => db.code().as_deref() == Some("55P03"),
            _ => false,
        }
    }
}

/// Failure to build the connection pools or to probe durable commits.
#[derive(Debug, thiserror::Error)]
pub enum PoolError {
    /// A pool could not establish its initial connection.
    #[error("failed to connect: {0}")]
    Connect(#[source] sqlx::Error),
    /// A connection could not be acquired from a pool.
    #[error("failed to acquire a connection: {0}")]
    Acquire(#[source] sqlx::Error),
    /// The durable-commit probe did not finish in time.
    #[error("durable commit probe timed out")]
    ProbeTimeout,
    /// A connection URL is not a `postgres://` or `postgresql://` URL the driver accepts; the
    /// URL itself is never part of the error.
    #[error("not a valid PostgreSQL URL (postgres:// or postgresql://)")]
    InvalidUrl,
    /// A timeout in the pool configuration is zero.
    #[error("invalid pool configuration: {0}")]
    Config(&'static str),
    /// A pool did not drain within `close_timeout`; a connection was still checked out.
    #[error("pool `{pool}` did not drain within the close timeout")]
    CloseTimeout { pool: &'static str },
    /// RDS IAM authentication is configured and no token could be issued for a new connection;
    /// the connection is refused, never made with a password instead. The reason never carries a
    /// token.
    #[error("no RDS IAM token could be issued, the connection is refused: {0}")]
    IamToken(String),
    /// A query failed.
    #[error("database error: {0}")]
    Db(#[source] sqlx::Error),
}
