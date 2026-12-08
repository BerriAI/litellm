use std::{fmt::Display, net::IpAddr, path::Path};

use sqlx::{PgPool, migrate::Migrator};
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
