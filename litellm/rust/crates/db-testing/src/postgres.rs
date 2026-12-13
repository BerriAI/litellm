//! Isolated migrated databases for tests that need independent connections and real commits.

use std::{fmt::Display, net::IpAddr, path::Path, time::Duration};

use sqlx::{PgPool, Transaction, migrate::Migrator};
use testcontainers_modules::{
    postgres::Postgres,
    testcontainers::{ContainerAsync, ImageExt, runners::AsyncRunner},
};

use crate::{Error, PRISMA_MIGRATIONS_DIR, prisma_migrations};

const POSTGRES_TAG: &str =
    "16@sha256:e17e86066e5ef83e0952a9347f5c792b7ece00972e2aa787a6986f471b3dd3d5";

pub(crate) const USER: &str = "postgres";
pub(crate) const DATABASE: &str = "postgres";
pub(crate) const PORT: u16 = 5432;

/// Independent databases so a test can keep the reader behind the writer for as long as it needs.
pub struct DatabasePair {
    pub writer: MigratedPostgres,
    pub reader: MigratedPostgres,
}

impl DatabasePair {
    pub async fn start() -> Result<Self, Error> {
        let (writer, reader) =
            tokio::try_join!(MigratedPostgres::start(), MigratedPostgres::start())?;
        Ok(Self { writer, reader })
    }
}

pub struct MigratedPostgres {
    _container: ContainerAsync<Postgres>,
    bridge_address: IpAddr,
    url: String,
    password: String,
    pool: PgPool,
}

impl MigratedPostgres {
    pub async fn start() -> Result<Self, Error> {
        let password = uuid::Uuid::new_v4().simple().to_string();
        let container = Postgres::default()
            .with_password(&password)
            .with_tag(POSTGRES_TAG)
            .start()
            .await?;
        let bridge_address = container.get_bridge_ip_address().await?;
        let url = connection_url(
            "postgres",
            USER,
            &password,
            container.get_host().await?,
            container.get_host_port_ipv4(PORT).await?,
        );
        let pool = PgPool::connect(&url).await?;
        Migrator::with_migrations(prisma_migrations(Path::new(PRISMA_MIGRATIONS_DIR))?)
            .run(&pool)
            .await?;
        Ok(Self {
            _container: container,
            bridge_address,
            url,
            password,
            pool,
        })
    }

    /// New sessions prefer `"Other Schema"`. Tests choose which public tables to mirror there.
    pub async fn start_with_shadow_schema() -> Result<Self, Error> {
        let postgres = Self::start().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "DDL for a disposable test database"
        )]
        sqlx::raw_sql(
            r#"CREATE SCHEMA "Other Schema";
               ALTER ROLE postgres IN DATABASE postgres SET search_path = 'Other Schema', public"#,
        )
        .execute(postgres.pool())
        .await?;
        postgres.pool.close().await;
        let pool = PgPool::connect(postgres.url()).await?;
        Ok(Self { pool, ..postgres })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn password(&self) -> &str {
        &self.password
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// Where another container on Docker's default bridge reaches this Postgres, on `PORT`.
    pub(crate) fn bridge_address(&self) -> IpAddr {
        self.bridge_address
    }
}

/// Wait for a second session to block on a lock held by this connection's open transaction.
pub async fn wait_until_blocking(
    blocker: &mut Transaction<'_, sqlx::Postgres>,
) -> Result<(), Error> {
    tokio::time::timeout(Duration::from_secs(10), async {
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

pub(crate) fn connection_url(
    scheme: &str,
    user: &str,
    password: &str,
    host: impl Display,
    port: u16,
) -> String {
    [
        scheme,
        "://",
        user,
        ":",
        password,
        "@",
        &format!("{host}:{port}"),
        "/",
        DATABASE,
    ]
    .concat()
}
