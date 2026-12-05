use std::{path::Path, time::Duration};

use litellm_db_migrate::{PrismaFolder, SqlxConnector, Target};
use sqlx::PgPool;
use testcontainers_modules::{
    postgres::Postgres,
    testcontainers::{ContainerAsync, ImageExt, runners::AsyncRunner},
};

use crate::{Error, PRISMA_MIGRATIONS_DIR};

const POSTGRES_TAG: &str =
    "16@sha256:e17e86066e5ef83e0952a9347f5c792b7ece00972e2aa787a6986f471b3dd3d5";
const DEPLOY_TIMEOUT: Duration = Duration::from_secs(600);
const LOCK_TIMEOUT: Duration = Duration::from_secs(30);

/// A fresh PostgreSQL container with nothing in it.
pub struct EmptyPostgres {
    _container: ContainerAsync<Postgres>,
    url: String,
}

impl EmptyPostgres {
    pub async fn start() -> Result<Self, Error> {
        let container = Postgres::default().with_tag(POSTGRES_TAG).start().await?;
        let url = format!(
            "postgres://postgres:postgres@{}:{}/postgres",
            container.get_host().await?,
            container.get_host_port_ipv4(5432).await?,
        );
        Ok(Self {
            _container: container,
            url,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }
}

/// A PostgreSQL container with every shipped migration applied the way a deploy applies them.
pub struct MigratedPostgres {
    postgres: EmptyPostgres,
    pool: PgPool,
}

impl MigratedPostgres {
    pub async fn start() -> Result<Self, Error> {
        let postgres = EmptyPostgres::start().await?;
        migrate(postgres.url()).await?;
        let pool = PgPool::connect(postgres.url()).await?;
        Ok(Self { postgres, pool })
    }

    pub fn url(&self) -> &str {
        self.postgres.url()
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }
}

/// Applies every shipped migration to the `public` schema of `url` the way a deploy applies them, returning how
/// many were pending.
pub async fn migrate(url: &str) -> Result<usize, Error> {
    let target = Target {
        schema: "public",
        lock_timeout: LOCK_TIMEOUT,
    };
    let shipped = PrismaFolder(Path::new(PRISMA_MIGRATIONS_DIR));
    let applied = litellm_db_migrate::deploy(
        &SqlxConnector::new(url.parse()?),
        &shipped,
        &target,
        DEPLOY_TIMEOUT,
    )
    .await?;
    Ok(applied)
}
