//! Errors shared by the PostgreSQL adapters.

/// A value read from or destined for PostgreSQL that has no Rust representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DbError {
    /// Epoch microseconds outside the range `jiff::Timestamp` can represent.
    #[error("timestamp {0} microseconds since epoch is out of range")]
    TimestampOutOfRange(i64),
}
