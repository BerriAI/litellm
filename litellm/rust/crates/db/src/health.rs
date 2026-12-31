use sqlx::{Connection, Postgres, pool::PoolConnection};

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
    writer_connection(pools).await?.ping().await?;
    Ok(Reachability::Pinged)
}

/// One connection opened for a check runs on its own task, so it still joins the pool when the check's caller gives
/// up. Otherwise a server slower to connect to than that deadline is dialed from scratch on every check and never
/// passes. It keeps its pool slot until the connect timeout, so only one runs at a time, or one per abandoned check
/// through an outage would leave the lookups no slots once the database is back. Closing the pool cancels it, since
/// sqlx's close waits for every slot.
async fn writer_connection(pools: &Pools) -> Result<PoolConnection<Postgres>, Error> {
    let Some(connecting) = pools.start_health_check_connecting() else {
        return pools
            .writer_only()
            .await
            .map(|checkout| checkout.connection);
    };
    let pools = pools.clone();
    let opened = litellm_call_scope::spawn_detached(async move {
        let _connecting = connecting;
        let checkout = pools
            .writer()
            .close_event()
            .do_until(pools.writer_only_within_connect_timeout())
            .await??;
        Ok(checkout.connection)
    });
    match opened.await {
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
        ConnectOptions, ErrorKind, PoolLimits, Pools,
        test_support::{database_connect_options, local_connect_options},
        within,
    };

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn answers_when_the_database_is_up() -> Result<(), Box<dyn StdError>> {
        let reachability = health_check(&Pools::new(&database_connect_options()?, None)?).await?;

        assert_eq!(reachability, Reachability::Pinged);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_saturated_writer_answers_busy_without_waiting_for_a_connection()
    -> Result<(), Box<dyn StdError>> {
        let endpoint = database_connect_options()?;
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
        let pools = Pools::new(&database_connect_options()?, None)?;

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

    async fn silent_server() -> Result<(u16, tokio::task::JoinHandle<()>), Box<dyn StdError>> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let server = litellm_call_scope::spawn_detached(async move {
            let mut silent = Vec::new();
            while let Ok((stream, _)) = listener.accept().await {
                silent.push(stream);
            }
        });
        Ok((port, server))
    }

    async fn abandon_a_check(pools: &Pools) {
        assert!(health_check(pools).now_or_never().is_none());
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    #[rstest]
    #[tokio::test]
    async fn a_slot_still_connecting_to_a_silent_server_does_not_pass_the_next_check()
    -> Result<(), Box<dyn StdError>> {
        let (port, server) = silent_server().await?;
        let pools = Pools::new(&local_connect_options(port), None)?;

        abandon_a_check(&pools).await;
        let next = within(Some(Duration::from_millis(500)), health_check(&pools)).await;
        server.abort();

        assert!(next.is_err(), "{next:?}");
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn the_pool_closes_promptly_after_a_check_against_a_silent_server_is_abandoned()
    -> Result<(), Box<dyn StdError>> {
        let (port, server) = silent_server().await?;
        let pools = Pools::new(&local_connect_options(port), None)?;

        abandon_a_check(&pools).await;
        let closed = tokio::time::timeout(Duration::from_secs(1), pools.close()).await;
        server.abort();

        assert!(closed.is_ok(), "closing waited for the abandoned connect");
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn an_abandoned_connect_to_a_silent_server_frees_its_slot_at_the_connect_timeout()
    -> Result<(), Box<dyn StdError>> {
        let (port, server) = silent_server().await?;
        let endpoint = local_connect_options(port);
        let pools = Pools::new(
            &ConnectOptions {
                pool: PoolLimits {
                    connect_timeout_seconds: Some(0.2),
                    ..endpoint.pool
                },
                ..endpoint
            },
            None,
        )?;

        abandon_a_check(&pools).await;
        let freed = tokio::time::timeout(Duration::from_secs(2), async {
            while pools.writer().size() > 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        server.abort();

        assert!(
            freed.is_ok(),
            "the abandoned connect kept its slot past the connect timeout"
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn abandoned_checks_against_a_silent_server_hold_at_most_one_pool_slot()
    -> Result<(), Box<dyn StdError>> {
        let (port, server) = silent_server().await?;
        let mut endpoint = local_connect_options(port);
        endpoint.pool.max_connections = 4;
        let pools = Pools::new(&endpoint, None)?;

        for _ in 0..5 {
            assert!(health_check(&pools).now_or_never().is_none());
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        let held = pools.writer().size();
        server.abort();

        assert!(held <= 1, "{held} pool slots held by abandoned checks");
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn a_refusing_server_fails_the_check_long_before_the_pool_timeout()
    -> Result<(), Box<dyn StdError>> {
        let closed_port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        let pools = Pools::new(&local_connect_options(closed_port), None)?;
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
