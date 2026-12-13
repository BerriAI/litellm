use std::{io, path::PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("reading {path}")]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("starting a container")]
    Container(#[from] testcontainers_modules::testcontainers::TestcontainersError),
    #[error("accessing the Postgres container")]
    Connect(#[from] sqlx::Error),
    #[error("no other session waited on the fixture transaction before the deadline")]
    LockWaitTimeout(#[source] tokio::time::error::Elapsed),
    #[error("applying the Prisma migrations")]
    Migrate(#[from] sqlx::migrate::MigrateError),
    #[error("running cargo sqlx prepare")]
    Prepare(#[source] io::Error),
}
