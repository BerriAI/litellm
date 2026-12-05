//! A virtual key read through a real connection pooler, on the endpoint a host resolves from the url an
//! operator points at that pooler. A pooler refuses a connection over rules a direct Postgres does not have,
//! so only the pooler itself shows whether the pool's startup packet gets through.

mod support;

use litellm_db_resolve::{Limits, Overlay, Rule, WRITER_URL, interpret};
use litellm_db_testing::{MigratedPostgres, PoolMode, Pooler, PoolerImage};
use litellm_repositories::{KeyRepository, Side};
use rstest::rstest;

use support::{database_on, execute};

const TOKEN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// What the Python host lays over its `DATABASE_URL`.
fn host_overlay() -> Overlay {
    Overlay {
        limits: Limits {
            max_connections: Rule::OverUrl(2),
            acquire_timeout: Rule::UnderUrl(Some(10.0)),
            idle_timeout: Rule::UnderUrl(None),
            socket_timeout: Rule::UnderUrl(None),
        },
        unnamed_statements: false,
        session_timeouts: Vec::new(),
        client_identity: None,
    }
}

async fn key_read_through(url: &str) -> Option<String> {
    let (endpoint, _) = interpret(WRITER_URL, url, &host_overlay()).await.unwrap();
    KeyRepository::new(database_on(&endpoint))
        .find(TOKEN, Side::Writer)
        .await
        .unwrap()
        .map(|key| key.view().token.clone())
}

#[rstest]
#[case::pgbouncer_session(PoolerImage::PgBouncer, PoolMode::Session)]
#[case::pgbouncer_transaction(PoolerImage::PgBouncer, PoolMode::Transaction)]
#[case::supavisor_session(PoolerImage::Supavisor, PoolMode::Session)]
#[case::supavisor_transaction(PoolerImage::Supavisor, PoolMode::Transaction)]
#[tokio::test(flavor = "multi_thread")]
async fn a_key_is_read_through_a_pooler(#[case] image: PoolerImage, #[case] mode: PoolMode) {
    let postgres = MigratedPostgres::start().await.unwrap();
    execute(
        postgres.pool(),
        r#"INSERT INTO "LiteLLM_VerificationToken" (token, key_name)
           VALUES ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'sk-...abcd')"#,
    )
    .await;
    let pooler = Pooler::start(image, mode, &postgres).await.unwrap();
    let url = match mode {
        PoolMode::Session => pooler.url().to_owned(),
        PoolMode::Transaction => format!("{}?pgbouncer=true", pooler.url()),
    };

    assert_eq!(key_read_through(&url).await, Some(TOKEN.to_owned()));
}

/// A migrated Postgres whose tables live in the `tenant` schema, holding the key under `TOKEN`.
async fn tenant_postgres() -> MigratedPostgres {
    let postgres = MigratedPostgres::start().await.unwrap();
    execute(postgres.pool(), "ALTER SCHEMA public RENAME TO tenant").await;
    execute(postgres.pool(), "CREATE SCHEMA public").await;
    execute(
        postgres.pool(),
        r#"INSERT INTO tenant."LiteLLM_VerificationToken" (token, key_name)
           VALUES ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'sk-...abcd')"#,
    )
    .await;
    postgres
}

#[rstest]
#[case::pgbouncer(PoolerImage::PgBouncer)]
#[case::supavisor(PoolerImage::Supavisor)]
#[tokio::test(flavor = "multi_thread")]
async fn a_custom_schema_reaches_a_key_through_a_session_pooler(#[case] image: PoolerImage) {
    let postgres = tenant_postgres().await;
    let pooler = Pooler::start(image, PoolMode::Session, &postgres)
        .await
        .unwrap();
    let url = format!("{}?schema=tenant", pooler.url());

    assert_eq!(key_read_through(&url).await, Some(TOKEN.to_owned()));
}

// A transaction pooler hands each transaction any server connection, so no client can set the schema there
// and the role supplies it. The pool only has to connect.
#[tokio::test(flavor = "multi_thread")]
async fn a_schema_set_on_the_role_reaches_a_key_through_a_transaction_pooler() {
    let postgres = tenant_postgres().await;
    execute(
        postgres.pool(),
        "ALTER ROLE postgres IN DATABASE postgres SET search_path = tenant",
    )
    .await;
    let pooler = Pooler::start(PoolerImage::PgBouncer, PoolMode::Transaction, &postgres)
        .await
        .unwrap();
    let url = format!("{}?schema=tenant&pgbouncer=true", pooler.url());

    assert_eq!(key_read_through(&url).await, Some(TOKEN.to_owned()));
}
