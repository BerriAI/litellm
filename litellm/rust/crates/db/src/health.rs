use sqlx::{Connection, pool::PoolConnection};

use crate::{Error, Pools};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reachability {
    Pinged,
    /// Every writer connection is checked out, so a ping would measure the queue rather than the server. The
    /// lookups waiting in that queue have their own deadline, which judges contention.
    Busy,
}

pub async fn health_check(pools: &Pools) -> Result<Reachability, Error> {
    if pools.writer_is_saturated() {
        return Ok(Reachability::Busy);
    }
    writer_connection_outliving_the_caller(pools)
        .await?
        .ping()
        .await?;
    Ok(Reachability::Pinged)
}

/// Opening the connection runs on its own task, so a caller that gives up still leaves it in the pool. Otherwise
/// a server slower to connect to than the caller's deadline is dialed from scratch on every check and never passes.
async fn writer_connection_outliving_the_caller(
    pools: &Pools,
) -> Result<PoolConnection<sqlx::Postgres>, Error> {
    let pools = pools.clone();
    match litellm_call_scope::spawn_detached(async move { pools.writer_only().await }).await {
        Ok(acquired) => acquired,
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        Err(_) => Err(sqlx::Error::PoolClosed.into()),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        error::Error as StdError,
        time::{Duration, Instant},
    };

    use futures_util::FutureExt;
    use rstest::rstest;

    use super::{Reachability, health_check};
    use crate::{
        ErrorKind, Pools,
        test_support::{database_endpoint, local_endpoint},
        within,
    };

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn answers_when_the_database_is_up() -> Result<(), Box<dyn StdError>> {
        let reachability = health_check(&Pools::new(&database_endpoint()?, None)?).await?;

        assert_eq!(reachability, Reachability::Pinged);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_saturated_writer_answers_busy_without_waiting_for_a_connection()
    -> Result<(), Box<dyn StdError>> {
        let endpoint = database_endpoint()?;
        let pools = Pools::new(&endpoint, None)?;
        let mut held = Vec::new();
        for _ in 0..endpoint.pool.max_connections {
            held.push(pools.writer_only().await?);
        }

        let while_saturated =
            within(Some(Duration::from_millis(500)), health_check(&pools)).await?;
        drop(held.pop());
        tokio::time::timeout(Duration::from_secs(1), async {
            while pools.writer().num_idle() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let after_one_is_released = health_check(&pools).await?;

        assert_eq!(
            (while_saturated, after_one_is_released),
            (Reachability::Busy, Reachability::Pinged)
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_connection_still_opening_when_the_caller_gives_up_joins_the_pool()
    -> Result<(), Box<dyn StdError>> {
        let pools = Pools::new(&database_endpoint()?, None)?;

        let gave_up = health_check(&pools).now_or_never().is_none();
        let joined = tokio::time::timeout(Duration::from_secs(5), async {
            while pools.writer().num_idle() == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;

        assert!(
            gave_up,
            "the first poll should still be opening the connection"
        );
        assert!(
            joined.is_ok(),
            "the connection was abandoned with the caller"
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn a_refusing_server_fails_the_check_long_before_the_pool_timeout()
    -> Result<(), Box<dyn StdError>> {
        let closed_port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        let pools = Pools::new(&local_endpoint(closed_port), None)?;
        let started = Instant::now();

        let error = health_check(&pools)
            .await
            .err()
            .ok_or("a refusing server passed the health check")?;

        assert_eq!(error.kind(), ErrorKind::Unreachable);
        assert!(started.elapsed() < Duration::from_secs(5));
        Ok(())
    }
}
