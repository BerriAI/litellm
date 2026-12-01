mod error;
mod postgres;

pub use error::Error;
pub use postgres::{EmptyPostgres, MigratedPostgres, migrate};

pub const PRISMA_MIGRATIONS_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../proxy-extras/litellm_proxy_extras/migrations"
);
