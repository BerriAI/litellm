use std::{env, io};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("starting the Postgres container")]
    Container(#[from] testcontainers_modules::testcontainers::TestcontainersError),
    #[error("connecting to the Postgres container")]
    Connect(#[from] sqlx::Error),
    #[error("applying the Prisma migrations")]
    Migrate(#[from] litellm_db_migrate::Error),
    #[error("reading DATABASE_URL")]
    DatabaseUrl(#[source] env::VarError),
    #[error("running cargo sqlx prepare")]
    Prepare(#[source] io::Error),
}
