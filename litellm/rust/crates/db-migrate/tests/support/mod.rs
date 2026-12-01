//! Helpers the engine's PostgreSQL tests share: a container per test and migrations held in memory.
#![allow(
    dead_code,
    reason = "each test crate uses a different subset of these helpers"
)]

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use litellm_db_migrate::{
    Connector, Error, MigrationSource, Session, SqlxConnector, SqlxSession, Target,
};
use litellm_db_testing::EmptyPostgres;
use sha2::{Digest, Sha256};

pub const TIMEOUT: Duration = Duration::from_secs(60);

pub struct Database {
    pub postgres: EmptyPostgres,
    pub connector: SqlxConnector,
}

impl Database {
    pub async fn start() -> Self {
        let postgres = EmptyPostgres::start().await.unwrap();
        let connector = SqlxConnector::new(postgres.url().parse().unwrap());
        Self {
            postgres,
            connector,
        }
    }

    pub async fn session(&self) -> SqlxSession {
        self.connector.coordinator().await.unwrap()
    }

    pub async fn rows(&self, sql: &str) -> Vec<Vec<Option<String>>> {
        self.session().await.query(sql, &[]).await.unwrap()
    }

    pub async fn run(&self, sql: &str) {
        self.session().await.batch(sql).await.unwrap();
    }
}

/// The migrations a test ships, held in memory.
#[derive(Clone)]
pub struct Scripts(BTreeMap<String, String>);

impl Scripts {
    pub fn new(scripts: &[(&str, &str)]) -> Self {
        Self(
            scripts
                .iter()
                .map(|(name, sql)| ((*name).to_owned(), (*sql).to_owned()))
                .collect(),
        )
    }

    /// The same migrations with `name` added or its SQL replaced, as the next build ships them.
    pub fn with(&self, name: &str, sql: &str) -> Self {
        let mut scripts = self.0.clone();
        scripts.insert(name.to_owned(), sql.to_owned());
        Self(scripts)
    }
}

impl MigrationSource for Scripts {
    fn names(&self) -> Result<BTreeSet<String>, Error> {
        Ok(self.0.keys().cloned().collect())
    }

    fn read(&self, name: &str) -> Result<Option<Vec<u8>>, Error> {
        Ok(self.0.get(name).map(|sql| sql.clone().into_bytes()))
    }
}

pub fn target(schema: &str) -> Target<'_> {
    Target {
        schema,
        lock_timeout: TIMEOUT,
    }
}

pub fn row(values: &[Option<&str>]) -> Vec<Option<String>> {
    values
        .iter()
        .map(|value| value.map(str::to_owned))
        .collect()
}

pub fn checksum(sql: &str) -> String {
    hex::encode(Sha256::digest(sql))
}
