//! A virtual key read through a real connection pooler, on the endpoint a host resolves from the url an
//! operator points at that pooler. A pooler refuses a connection over rules a direct Postgres does not have,
//! so only the pooler itself shows whether the pool's startup packet gets through.

use std::sync::Arc;

use litellm_db::{Observer, Pools, QueryEvent};
use litellm_db_resolve::{
    Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, Rule, WRITER_URL, interpret,
};
use litellm_db_testing::{MigratedPostgres, PoolMode, Pooler, PoolerImage};
use litellm_repositories::{Database, KeyRepository, Side, TeamRepository};
use rstest::rstest;
use tokio::task::JoinSet;

struct NoEvents;

impl Observer for NoEvents {
    fn record(&self, _: QueryEvent) {}
}

/// What the Python host lays over its `DATABASE_URL`.
fn host_overlay(max_connections: u32) -> Overlay {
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

async fn postgres_with_key() -> (MigratedPostgres, String) {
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
    (postgres, token)
}

async fn repositories(url: &str) -> Database {
    repositories_with_max_connections(url, 2).await
}

async fn repositories_with_max_connections(url: &str, max_connections: u32) -> Database {
    let (endpoint, _) = interpret(WRITER_URL, url, &host_overlay(max_connections))
        .await
        .unwrap();
    Database::new(
        Pools::new(&endpoint, None).unwrap(),
        Arc::new(NoEvents),
        None,
        endpoint.names_statements(),
    )
}

async fn key_read_through(url: &str, token: &str) -> Option<String> {
    KeyRepository::new(repositories(url).await)
        .find(token, Side::Writer)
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
    let (postgres, token) = postgres_with_key().await;
    let pooler = Pooler::start(image, mode, &postgres).await.unwrap();
    let url = match mode {
        PoolMode::Session => pooler.url().to_owned(),
        PoolMode::Transaction => format!("{}?pgbouncer=true", pooler.url()),
    };

    assert_eq!(key_read_through(&url, &token).await, Some(token));
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn concurrent_auth_reads_return_the_requested_keys_and_teams_through_pgbouncer() {
    let postgres = MigratedPostgres::start().await.unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "the insert seeds the test fixture"
    )]
    let fixtures: Vec<(String, String)> = sqlx::query_as(
        r#"WITH teams AS (
               INSERT INTO "LiteLLM_TeamTable" (team_id)
               SELECT 'pooler-team-' || id FROM generate_series(1, 32) AS id
               RETURNING team_id
           )
           INSERT INTO "LiteLLM_VerificationToken" (token, team_id)
           SELECT md5(team_id), team_id FROM teams
           RETURNING token, team_id"#,
    )
    .fetch_all(postgres.pool())
    .await
    .unwrap();

    let pooler = Pooler::pgbouncer(PoolMode::Transaction, &postgres, 2)
        .await
        .unwrap();
    let database =
        repositories_with_max_connections(&format!("{}?pgbouncer=true", pooler.url()), 4).await;
    let keys = Arc::new(KeyRepository::new(database.clone()));
    let teams = Arc::new(TeamRepository::new(database));
    let reads: JoinSet<_> = fixtures
        .into_iter()
        .map(|(token, team_id)| {
            let keys = Arc::clone(&keys);
            let teams = Arc::clone(&teams);
            async move {
                let (key, team) = tokio::try_join!(
                    keys.find(&token, Side::Read),
                    teams.find_with_model_aliases(&team_id, Side::Read),
                )
                .expect("pooled auth lookups should succeed");
                let key = key.expect("the requested virtual key should exist");
                assert_eq!(key.view().token, token);
                assert_eq!(key.view().team_id.as_deref(), Some(team_id.as_str()));
                let team = team.expect("the requested team should exist");
                assert_eq!(serde_json::to_value(team).unwrap()["team_id"], team_id);
            }
        })
        .collect();
    reads.join_all().await;
}

async fn configure_schema(postgres: &MigratedPostgres, ddl: &'static str) {
    #[expect(
        clippy::disallowed_methods,
        reason = "schema DDL configures the test database"
    )]
    sqlx::raw_sql(ddl).execute(postgres.pool()).await.unwrap();
}

async fn tenant_postgres() -> (MigratedPostgres, String) {
    let (postgres, token) = postgres_with_key().await;
    configure_schema(
        &postgres,
        "ALTER SCHEMA public RENAME TO tenant; CREATE SCHEMA public",
    )
    .await;
    (postgres, token)
}

#[rstest]
#[case::pgbouncer_session(PoolerImage::PgBouncer, PoolMode::Session)]
#[case::pgbouncer_transaction(PoolerImage::PgBouncer, PoolMode::Transaction)]
#[case::supavisor_session(PoolerImage::Supavisor, PoolMode::Session)]
#[case::supavisor_transaction(PoolerImage::Supavisor, PoolMode::Transaction)]
#[tokio::test(flavor = "multi_thread")]
async fn a_custom_schema_reaches_a_key_through_a_pooler(
    #[case] image: PoolerImage,
    #[case] mode: PoolMode,
) {
    let (postgres, token) = tenant_postgres().await;
    let pooler = Pooler::start(image, mode, &postgres).await.unwrap();
    let url = match mode {
        PoolMode::Session => format!("{}?schema=tenant", pooler.url()),
        PoolMode::Transaction => format!("{}?schema=tenant&pgbouncer=true", pooler.url()),
    };

    assert_eq!(key_read_through(&url, &token).await, Some(token));
}
