//! Identifier and timestamp conversions between domain types and PostgreSQL column values.
//!
//! sqlx 0.8.6 has no jiff support, so `timestamptz` crosses the wire as epoch microseconds
//! (`bigint`): written as `timestamptz 'epoch' + $n::bigint * interval '1 microsecond'`, read as
//! `(extract(epoch from col) * 1000000)::bigint`. These two functions are the only place the
//! conversion happens.

use std::time::Duration;

use jiff::Timestamp;
use ulid::Ulid;
use uuid::Uuid;

use crate::error::DbError;

/// The `uuid` column value of a ULID (same 128 bits).
pub fn to_uuid(u: Ulid) -> Uuid {
    Uuid::from(u)
}

/// The ULID stored in a `uuid` column.
pub fn from_uuid(u: Uuid) -> Ulid {
    Ulid::from(u)
}

/// Microseconds since the Unix epoch, the wire form of a `timestamptz` parameter.
pub fn ts_to_micros(t: Timestamp) -> i64 {
    t.as_microsecond()
}

/// Rebuilds a timestamp from epoch microseconds read from the database.
pub fn ts_from_micros(us: i64) -> Result<Timestamp, DbError> {
    Timestamp::from_microsecond(us).map_err(|_| DbError::TimestampOutOfRange(us))
}

/// Whole microseconds of `d`, the wire form of an interval parameter
/// (`$n::bigint * interval '1 microsecond'`).
pub fn duration_to_micros(d: Duration) -> Result<i64, DbError> {
    i64::try_from(d.as_micros()).map_err(|_| DbError::DurationOutOfRange(d))
}
