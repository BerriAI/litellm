//! Resolve test URLs through the same endpoint parser as the Python host.

use std::{sync::Arc, time::Duration};

use litellm_db::{Observer, Pools, QueryEvent};
use litellm_db_resolve::{
    Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, REPLICA_URL, Rule, WRITER_URL, interpret,
};
use litellm_db_testing::MigratedPostgres;
use litellm_repositories::Database;

struct NoEvents;

impl Observer for NoEvents {
    fn record(&self, _: QueryEvent) {}
}

/// What the Python host lays over its `DATABASE_URL`.
pub fn host_overlay(max_connections: u32) -> Overlay {
    Overlay {
        limits: Limits {
            max_connections: Rule::OverUrl(max_connections),
            acquire_timeout: Rule::UnderUrl(Some(10.0)),
            connect_timeout: Rule::UnderUrl(Some(PRISMA_CONNECT_TIMEOUT_SECONDS)),
            idle_timeout: Rule::UnderUrl(None),
            socket_timeout: Rule::UnderUrl(None),
        },
        unnamed_statements: false,
        session_timeouts: Vec::new(),
        client_identity: None,
    }
}

pub async fn configure_schema(postgres: &MigratedPostgres, ddl: &'static str) {
    #[expect(
        clippy::disallowed_methods,
        reason = "schema DDL configures the test database"
    )]
    sqlx::raw_sql(ddl).execute(postgres.pool()).await.unwrap();
}

pub async fn database(
    writer: &str,
    reader: Option<&str>,
    max_connections: u32,
    socket_timeout: Option<Duration>,
) -> Database {
    let overlay = host_overlay(max_connections);
    let (writer, _) = interpret(WRITER_URL, writer, &overlay).await.unwrap();
    let reader = match reader {
        Some(url) => Some(interpret(REPLICA_URL, url, &overlay).await.unwrap().0),
        None => None,
    };
    let named = writer.names_statements() && reader.as_ref().is_none_or(|r| r.names_statements());
    Database::new(
        Pools::new(&writer, reader.as_ref()).unwrap(),
        Arc::new(NoEvents),
        socket_timeout,
        named,
    )
}
