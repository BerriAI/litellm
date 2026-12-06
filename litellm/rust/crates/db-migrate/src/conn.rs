//! Puts the engine's deadline on every host call, so a host never has to know about migration timeouts.

use std::{future::Future, time::Duration};

use tokio::time::{Instant, timeout_at};

use crate::{DbError, Error, Row, Session, SqlState};

/// How long cleanup after a failure may take once the deploy deadline has passed or the statement broke.
pub(crate) const CLEANUP_TIMEOUT: Duration = Duration::from_secs(5);

/// A host call that failed or ran past its deadline.
#[derive(Debug)]
pub(crate) enum Fault {
    Db(DbError),
    Timeout,
}

impl From<Fault> for Error {
    fn from(fault: Fault) -> Self {
        match fault {
            Fault::Timeout => Self::Timeout,
            Fault::Db(error) => match &error.sqlstate {
                Some(SqlState::QueryCanceled) => Self::Timeout,
                Some(state) if !state.is_connection() => Self::Query(error),
                _ => Self::Connection(error),
            },
        }
    }
}

pub(crate) async fn within<T>(
    deadline: Instant,
    call: impl Future<Output = Result<T, DbError>>,
) -> Result<T, Fault> {
    timeout_at(deadline, call)
        .await
        .map_err(|_| Fault::Timeout)?
        .map_err(Fault::Db)
}

/// Opens a session before `deadline`, telling a missing database apart from an unreachable one.
pub(crate) async fn open<S: Session>(
    deadline: Instant,
    connect: impl Future<Output = Result<S, DbError>>,
) -> Result<Conn<S>, Error> {
    match within(deadline, connect).await {
        Ok(session) => Ok(Conn { session, deadline }),
        Err(Fault::Db(error)) if error.sqlstate == Some(SqlState::InvalidCatalogName) => {
            Err(Error::MissingDatabase(error))
        }
        Err(Fault::Db(error)) => Err(Error::Connection(error)),
        Err(Fault::Timeout) => Err(Error::Timeout),
    }
}

/// A host session whose every call ends by the current deadline.
pub(crate) struct Conn<S> {
    session: S,
    deadline: Instant,
}

impl<S: Session> Conn<S> {
    pub(crate) fn set_deadline(&mut self, deadline: Instant) {
        self.deadline = deadline;
    }

    pub(crate) fn clean_up_soon(&mut self) {
        self.deadline = Instant::now() + CLEANUP_TIMEOUT;
    }

    pub(crate) async fn query(
        &mut self,
        sql: &str,
        params: &[Option<&str>],
    ) -> Result<Vec<Row>, Fault> {
        within(self.deadline, self.session.query(sql, params)).await
    }

    pub(crate) async fn batch(&mut self, sql: &str) -> Result<(), Fault> {
        within(self.deadline, self.session.batch(sql)).await
    }

    /// Runs `sql` to the deadline, then runs `cancel` and gives the statement `CLEANUP_TIMEOUT` to report how it
    /// ended, so a cancelled statement fails with the server's own SQLSTATE.
    pub(crate) async fn batch_or_cancel(
        &mut self,
        sql: &str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), Fault> {
        let deadline = self.deadline;
        let statement = self.session.batch(sql);
        tokio::pin!(statement);
        tokio::select! {
            result = &mut statement => result.map_err(Fault::Db),
            () = tokio::time::sleep_until(deadline) => {
                cancel.await;
                within(Instant::now() + CLEANUP_TIMEOUT, statement).await
            }
        }
    }

    pub(crate) async fn prepare(&mut self, sql: &str) -> Result<(), Fault> {
        within(self.deadline, self.session.prepare(sql)).await
    }

    /// Whether the statement returned any row.
    pub(crate) async fn exists(
        &mut self,
        sql: &str,
        params: &[Option<&str>],
    ) -> Result<bool, Fault> {
        Ok(!self.query(sql, params).await?.is_empty())
    }

    /// The one text value of a statement that returns one row with one column.
    pub(crate) async fn scalar(
        &mut self,
        sql: &str,
        params: &[Option<&str>],
    ) -> Result<Option<String>, Fault> {
        let rows = self.query(sql, params).await?;
        Ok(match <[Row; 1]>::try_from(rows) {
            Ok([row]) => <[Option<String>; 1]>::try_from(row)
                .ok()
                .and_then(|[value]| value),
            Err(_) => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn db(code: Option<&str>) -> Fault {
        Fault::Db(DbError {
            sqlstate: code.map(|code| code.parse().unwrap()),
            message: "failure".into(),
        })
    }

    #[rstest]
    #[case::timeout(Fault::Timeout, "Timeout")]
    #[case::canceled(db(Some("57014")), "Timeout")]
    #[case::sql(db(Some("42P01")), "Query")]
    #[case::connection_exception(db(Some("08006")), "Connection")]
    #[case::client_side(db(None), "Connection")]
    fn classifies_host_failures(#[case] fault: Fault, #[case] expected: &str) {
        let error = Error::from(fault);
        let kind = match error {
            Error::Timeout => "Timeout",
            Error::Query(_) => "Query",
            Error::Connection(_) => "Connection",
            _ => "other",
        };
        assert_eq!(kind, expected);
    }
}
