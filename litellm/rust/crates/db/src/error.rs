use std::io;

use rustls::CertificateError;
use sqlx::postgres::{PgDatabaseError, PgSeverity};

use crate::DbFailure;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("database query failed")]
    Query(#[from] sqlx::Error),
    #[error("database query failed during connection acquisition")]
    ConnectProbe(#[source] std::io::Error),
    #[error("invalid pool duration")]
    InvalidDuration(#[from] std::time::TryFromFloatSecsError),
    /// A transaction did not commit within the deadline its caller gave it, so it was rolled back.
    #[error("transaction timed out")]
    TransactionTimedOut,
    #[error("transaction timed out during a statement")]
    TransactionStatementTimedOut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum ErrorKind {
    Unreachable,
    Capacity,
    Deadlock,
    SerializationFailure,
    LockTimeout,
    ReadOnly,
    StalePlan,
    DataRejected,
    Other,
}

impl Error {
    pub fn failure(&self) -> Option<DbFailure> {
        match self {
            Self::Query(sqlx::Error::RowNotFound) => Some(DbFailure::NotFound),
            Self::Query(sqlx::Error::Database(error)) => match error.kind() {
                sqlx::error::ErrorKind::UniqueViolation => Some(DbFailure::UniqueViolation),
                sqlx::error::ErrorKind::ForeignKeyViolation => Some(DbFailure::ForeignKeyViolation),
                _ => match self.kind() {
                    ErrorKind::Deadlock | ErrorKind::SerializationFailure => {
                        Some(DbFailure::WriteConflict)
                    }
                    ErrorKind::Unreachable
                    | ErrorKind::Capacity
                    | ErrorKind::LockTimeout
                    | ErrorKind::ReadOnly
                    | ErrorKind::StalePlan
                    | ErrorKind::DataRejected
                    | ErrorKind::Other => None,
                },
            },
            Self::Query(_)
            | Self::ConnectProbe(_)
            | Self::InvalidDuration(_)
            | Self::TransactionTimedOut
            | Self::TransactionStatementTimedOut => None,
        }
    }

    pub fn sqlstate(&self) -> Option<std::borrow::Cow<'_, str>> {
        match self {
            Self::Query(sqlx::Error::Database(error)) => error.code(),
            _ => None,
        }
    }

    pub fn constraint(&self) -> Option<&str> {
        match self {
            Self::Query(sqlx::Error::Database(error)) => error.constraint(),
            _ => None,
        }
    }

    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::ConnectProbe(_) | Self::Query(sqlx::Error::Io(_) | sqlx::Error::Tls(_)) => {
                ErrorKind::Unreachable
            }
            Self::Query(sqlx::Error::PoolTimedOut) => ErrorKind::Capacity,
            Self::Query(sqlx::Error::Database(error)) => sqlstate_kind(error.as_ref()),
            _ => ErrorKind::Other,
        }
    }

    pub fn is_retryable(&self) -> bool {
        matches!(
            self.kind(),
            ErrorKind::Unreachable
                | ErrorKind::Capacity
                | ErrorKind::Deadlock
                | ErrorKind::SerializationFailure
                | ErrorKind::LockTimeout
                | ErrorKind::StalePlan
        )
    }

    pub fn needs_fresh_connections(&self) -> bool {
        matches!(self.kind(), ErrorKind::ReadOnly | ErrorKind::StalePlan)
    }

    pub fn is_unavailable(&self) -> bool {
        matches!(self.kind(), ErrorKind::Unreachable | ErrorKind::Capacity)
    }

    /// The TLS handshake with the server failed, so retrying against the same server and certificate never helps.
    pub fn is_tls_rejection(&self) -> bool {
        match self {
            Self::Query(sqlx::Error::Tls(_)) => true,
            Self::Query(sqlx::Error::Io(error)) => rustls_error(error).is_some(),
            Self::Query(_)
            | Self::ConnectProbe(_)
            | Self::InvalidDuration(_)
            | Self::TransactionTimedOut
            | Self::TransactionStatementTimedOut => false,
        }
    }

    pub fn certificate_names_host_with_trailing_dot(&self) -> bool {
        match self {
            Self::Query(sqlx::Error::Io(error)) => names_host_with_trailing_dot(error),
            Self::Query(_)
            | Self::ConnectProbe(_)
            | Self::InvalidDuration(_)
            | Self::TransactionTimedOut
            | Self::TransactionStatementTimedOut => false,
        }
    }

    pub fn is_requeue_safe(&self) -> bool {
        match self {
            Self::ConnectProbe(_)
            | Self::Query(sqlx::Error::PoolTimedOut | sqlx::Error::PoolClosed)
            | Self::TransactionTimedOut
            | Self::TransactionStatementTimedOut => true,
            Self::Query(sqlx::Error::Database(_)) => self.kind() != ErrorKind::DataRejected,
            _ => false,
        }
    }
}

fn rustls_error(error: &io::Error) -> Option<&rustls::Error> {
    error
        .get_ref()
        .and_then(|cause| cause.downcast_ref::<rustls::Error>())
}

fn names_host_with_trailing_dot(error: &io::Error) -> bool {
    let Some(rustls::Error::InvalidCertificate(CertificateError::NotValidForNameContext {
        expected,
        presented,
    })) = rustls_error(error)
    else {
        return false;
    };
    let dialed = expected.to_str();
    let dialed = dialed.trim_end_matches('.');
    presented.iter().any(|name| {
        name.strip_prefix("DnsName(\"")
            .and_then(|name| name.strip_suffix(".\")"))
            .is_some_and(|name| name.eq_ignore_ascii_case(dialed))
    })
}

fn sqlstate_kind(error: &dyn sqlx::error::DatabaseError) -> ErrorKind {
    match error.code().as_deref() {
        Some("55000")
            if error
                .try_downcast_ref::<PgDatabaseError>()
                .is_some_and(|pg| pg.severity() == PgSeverity::Fatal) =>
        {
            ErrorKind::Unreachable
        }
        Some("0A000")
            if error
                .message()
                .contains("cached plan must not change result type") =>
        {
            ErrorKind::StalePlan
        }
        Some("53300") => ErrorKind::Capacity,
        Some("57P01" | "57P02" | "57P03" | "57P05") => ErrorKind::Unreachable,
        Some(code) if code.starts_with("08") => ErrorKind::Unreachable,
        Some("40P01") => ErrorKind::Deadlock,
        Some("40001") => ErrorKind::SerializationFailure,
        Some("55P03") => ErrorKind::LockTimeout,
        Some("25006") => ErrorKind::ReadOnly,
        Some(code)
            if code.starts_with("22") || code.starts_with("23") || code.starts_with("54") =>
        {
            ErrorKind::DataRejected
        }
        _ => ErrorKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use std::{error::Error as StdError, io};

    use rstest::rstest;
    use rustls::{CertificateError, pki_types::ServerName};
    use sqlx::PgPool;

    use super::{Error, ErrorKind};
    use crate::{DbFailure, test_support::database_pool};

    #[rstest]
    #[case::closed_pool(sqlx::Error::PoolClosed, ErrorKind::Other, false, false, true)]
    #[case::pool_timeout(sqlx::Error::PoolTimedOut, ErrorKind::Capacity, true, true, true)]
    #[case::io(
        sqlx::Error::Io(std::io::ErrorKind::ConnectionReset.into()),
        ErrorKind::Unreachable,
        true,
        true,
        false
    )]
    #[case::tls(
        sqlx::Error::Tls("handshake failed".into()),
        ErrorKind::Unreachable,
        true,
        true,
        false
    )]
    #[case::missing_row(sqlx::Error::RowNotFound, ErrorKind::Other, false, false, false)]
    fn classifies_client_errors(
        #[case] error: sqlx::Error,
        #[case] kind: ErrorKind,
        #[case] retryable: bool,
        #[case] unavailable: bool,
        #[case] requeue_safe: bool,
    ) {
        let missing = matches!(error, sqlx::Error::RowNotFound);
        let error = Error::from(error);
        assert_eq!(error.failure(), missing.then_some(DbFailure::NotFound));

        assert_eq!(error.kind(), kind);
        assert_eq!(error.is_retryable(), retryable);
        assert_eq!(error.is_unavailable(), unavailable);
        assert_eq!(error.is_requeue_safe(), requeue_safe);
    }

    fn name_mismatch(dialed: &str, presented: &str) -> sqlx::Error {
        let expected = ServerName::try_from(dialed).expect("a DNS name").to_owned();
        sqlx::Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            rustls::Error::InvalidCertificate(CertificateError::NotValidForNameContext {
                expected,
                presented: vec![format!("DnsName({presented:?})")],
            }),
        ))
    }

    #[rstest]
    #[case::dialed_with_the_dot(name_mismatch("db.example.com.", "db.example.com."), true)]
    #[case::dialed_without_the_dot(name_mismatch("db.example.com", "db.example.com."), true)]
    #[case::case_differs(name_mismatch("DB.example.com", "db.example.com."), true)]
    #[case::another_host_with_a_dot(name_mismatch("db.example.com", "other.example.com."), false)]
    #[case::another_host(name_mismatch("db.example.com", "other.example.com"), false)]
    #[case::connection_reset(sqlx::Error::Io(io::ErrorKind::ConnectionReset.into()), false)]
    #[case::pool_timeout(sqlx::Error::PoolTimedOut, false)]
    fn recognizes_a_certificate_that_names_the_host_with_a_trailing_dot(
        #[case] error: sqlx::Error,
        #[case] trailing_dot: bool,
    ) {
        assert_eq!(
            Error::from(error).certificate_names_host_with_trailing_dot(),
            trailing_dot
        );
    }

    #[rstest]
    #[case::certificate_rejected(name_mismatch("db.example.com", "other.example.com"), true)]
    #[case::handshake_alert(
        sqlx::Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            rustls::Error::AlertReceived(rustls::AlertDescription::HandshakeFailure),
        )),
        true
    )]
    #[case::tls_setup(sqlx::Error::Tls("server does not support TLS".into()), true)]
    #[case::connection_reset(sqlx::Error::Io(io::ErrorKind::ConnectionReset.into()), false)]
    #[case::other_io_cause(sqlx::Error::Io(io::Error::other("socket closed")), false)]
    #[case::pool_timeout(sqlx::Error::PoolTimedOut, false)]
    fn recognizes_a_failed_tls_handshake(#[case] error: sqlx::Error, #[case] rejected: bool) {
        assert_eq!(Error::from(error).is_tls_rejection(), rejected);
    }

    #[test]
    fn a_connection_probe_failure_is_not_a_tls_rejection() {
        assert!(!Error::ConnectProbe(io::ErrorKind::ConnectionRefused.into()).is_tls_rejection());
    }

    #[rstest]
    #[case::expired_during_statement(
        Error::TransactionStatementTimedOut,
        ErrorKind::Other,
        false,
        false,
        true
    )]
    #[case::transaction_timed_out(Error::TransactionTimedOut, ErrorKind::Other, false, false, true)]
    fn classifies_errors_raised_outside_sqlx(
        #[case] error: Error,
        #[case] kind: ErrorKind,
        #[case] retryable: bool,
        #[case] unavailable: bool,
        #[case] requeue_safe: bool,
    ) {
        assert_eq!(error.kind(), kind);
        assert_eq!(error.is_retryable(), retryable);
        assert_eq!(error.is_unavailable(), unavailable);
        assert_eq!(error.is_requeue_safe(), requeue_safe);
    }

    #[rstest]
    #[case::connection_capacity("53300", ErrorKind::Capacity, true, true, true)]
    #[case::deadlock("40P01", ErrorKind::Deadlock, true, false, true)]
    #[case::lock_unavailable("55P03", ErrorKind::LockTimeout, true, false, true)]
    #[case::serialization_failure("40001", ErrorKind::SerializationFailure, true, false, true)]
    #[case::read_only_after_failover("25006", ErrorKind::ReadOnly, false, false, true)]
    #[case::unique_violation("23505", ErrorKind::DataRejected, false, false, false)]
    #[case::foreign_key("23503", ErrorKind::DataRejected, false, false, false)]
    #[case::check_constraint("23514", ErrorKind::DataRejected, false, false, false)]
    #[case::numeric_overflow("22003", ErrorKind::DataRejected, false, false, false)]
    #[case::program_limit_exceeded("54000", ErrorKind::DataRejected, false, false, false)]
    #[case::admin_shutdown("57P01", ErrorKind::Unreachable, true, true, true)]
    #[case::cannot_connect_now("57P03", ErrorKind::Unreachable, true, true, true)]
    #[case::connection_failure("08006", ErrorKind::Unreachable, true, true, true)]
    #[case::object_in_wrong_state("55000", ErrorKind::Other, false, false, true)]
    #[case::undefined_table("42P01", ErrorKind::Other, false, false, true)]
    #[case::feature_not_supported_without_a_stale_plan(
        "0A000",
        ErrorKind::Other,
        false,
        false,
        true
    )]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn classifies_server_errors(
        #[case] code: &str,
        #[case] kind: ErrorKind,
        #[case] retryable: bool,
        #[case] unavailable: bool,
        #[case] requeue_safe: bool,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Test query must raise the requested SQLSTATE"
        )]
        let error = sqlx::query(sqlx::AssertSqlSafe(format!(
            "DO $$ BEGIN RAISE EXCEPTION USING ERRCODE = '{code}'; END $$"
        )))
        .execute(&mut *tx)
        .await
        .expect_err("PostgreSQL must raise the requested error");

        assert_eq!(
            error.as_database_error().and_then(|error| error.code()),
            Some(code.into())
        );
        let error = Error::from(error);
        let expected = match code {
            "23505" => Some(DbFailure::UniqueViolation),
            "23503" => Some(DbFailure::ForeignKeyViolation),
            "40P01" | "40001" => Some(DbFailure::WriteConflict),
            _ => None,
        };
        assert_eq!(error.failure(), expected);
        assert_eq!(error.kind(), kind);
        assert_eq!(error.is_retryable(), retryable);
        assert_eq!(error.is_unavailable(), unavailable);
        assert_eq!(error.is_requeue_safe(), requeue_safe);
        tx.rollback().await?;
        Ok(())
    }
}
