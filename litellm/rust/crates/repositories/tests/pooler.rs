//! A virtual key read through a real connection pooler, on the endpoint a host resolves from the url an
//! operator points at that pooler. A pooler refuses a connection over rules a direct Postgres does not have,
//! so only the pooler itself shows whether the pool's startup packet gets through.

use std::sync::Arc;

use litellm_db::{Observer, Pools, QueryEvent};
use litellm_db_resolve::{
    Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, Rule, WRITER_URL, interpret,
};
use litellm_db_testing::{MigratedPostgres, PoolMode, Pooler, PoolerImage};
use litellm_repositories::{Database, KeyRepository, Side};
use rstest::rstest;

struct NoEvents;

impl Observer for NoEvents {
    fn record(&self, _: QueryEvent) {}
}

/// What the Python host lays over its `DATABASE_URL`.
fn host_overlay() -> Overlay {
    Overlay {
        limits: Limits {
            max_connections: Rule::OverUrl(2),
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

#[rstest]
#[case::pgbouncer_session(PoolerImage::PgBouncer, PoolMode::Session)]
#[case::pgbouncer_transaction(PoolerImage::PgBouncer, PoolMode::Transaction)]
#[case::supavisor_session(PoolerImage::Supavisor, PoolMode::Session)]
#[case::supavisor_transaction(PoolerImage::Supavisor, PoolMode::Transaction)]
#[tokio::test(flavor = "multi_thread")]
async fn a_key_is_read_through_a_pooler(#[case] image: PoolerImage, #[case] mode: PoolMode) {
    let postgres = MigratedPostgres::start().await.unwrap();
    let token = "a".repeat(64);
    #[expect(
        clippy::disallowed_methods,
        reason = "the insert seeds the test fixture"
    )]
    sqlx::query(r#"INSERT INTO "LiteLLM_VerificationToken" (token) VALUES ($1)"#)
        .bind(&token)
        .execute(postgres.pool())
        .await
        .unwrap();
    let pooler = Pooler::start(image, mode, &postgres).await.unwrap();
    let url = match mode {
        PoolMode::Session => pooler.url().to_owned(),
        PoolMode::Transaction => format!("{}?pgbouncer=true", pooler.url()),
    };
    let (endpoint, _) = interpret(WRITER_URL, &url, &host_overlay()).await.unwrap();

    let database = Database::new(
        Pools::new(&endpoint, None).unwrap(),
        Arc::new(NoEvents),
        None,
        endpoint.names_statements(),
    );
    let found = KeyRepository::new(database)
        .find(&token, Side::Writer)
        .await
        .unwrap();

    assert_eq!(found.map(|key| key.view().token.clone()), Some(token));
}
