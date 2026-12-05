use sqlx::Connection;

use crate::{Error, Pools};

pub async fn health_check(pools: &Pools) -> Result<(), Error> {
    pools.writer_only().await?.ping().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        error::Error as StdError,
        time::{Duration, Instant},
    };

    use rstest::rstest;

    use super::health_check;
    use crate::{
        ErrorKind, Pools,
        test_support::{database_endpoint, local_endpoint},
    };

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn answers_when_the_database_is_up() -> Result<(), Box<dyn StdError>> {
        health_check(&Pools::new(&database_endpoint()?, None)?).await?;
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
