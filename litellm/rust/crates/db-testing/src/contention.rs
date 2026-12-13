//! Run a repository operation against an uncommitted write on another PostgreSQL session.

use std::{pin::pin, time::Duration};

use sqlx::{Postgres, Transaction};

use crate::Error;

const DEADLINE: Duration = Duration::from_secs(10);

/// How to end the transaction once the competing statement is waiting for it.
#[derive(Clone, Copy, Debug, strum::VariantArray)]
pub enum FirstWrite {
    Commit,
    Rollback,
}

/// Drive one contender on an isolated database. The first transaction must already hold the lock.
pub async fn run_contended<T>(
    mut first: Transaction<'_, Postgres>,
    finish: FirstWrite,
    contender: impl Future<Output = T>,
) -> Result<T, Error> {
    let mut contender = pin!(contender);
    tokio::select! {
        _ = &mut contender => return Err(Error::NoContention),
        observed = wait_until_blocking(&mut first) => observed?,
    }
    match finish {
        FirstWrite::Commit => first.commit().await?,
        FirstWrite::Rollback => first.rollback().await?,
    }
    tokio::time::timeout(DEADLINE, contender)
        .await
        .map_err(Error::ContenderTimeout)
}

/// Wait for a second session to block on a lock held by this connection's open transaction.
async fn wait_until_blocking(blocker: &mut Transaction<'_, Postgres>) -> Result<(), Error> {
    tokio::time::timeout(DEADLINE, async {
        loop {
            #[expect(
                clippy::disallowed_methods,
                reason = "Postgres lock state is test instrumentation"
            )]
            let waiting: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                    SELECT FROM pg_locks
                    WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
                )",
            )
            .fetch_one(&mut **blocker)
            .await?;
            if waiting {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .map_err(Error::LockWaitTimeout)?
}
