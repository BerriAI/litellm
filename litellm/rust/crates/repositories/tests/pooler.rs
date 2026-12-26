//! A virtual key read through a real connection pooler, on the endpoint a host resolves from the url an
//! operator points at that pooler. A pooler refuses a connection over rules a direct Postgres does not have,
//! so only the pooler itself shows whether the pool's startup packet gets through.

use std::{sync::Arc, time::Duration};

use litellm_core_utils::billable_route::Category;
use litellm_db::{Observer, Pools, QueryEvent};
use litellm_db_resolve::{
    Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, Rule, WRITER_URL, interpret,
};
use litellm_db_testing::{MigratedPostgres, PoolMode, Pooler, PoolerImage};
use litellm_repositories::TeamRepository;
use litellm_repositories::{
    ConfigRepository, Database, GatewayRequestCount, GatewayRequestRepository, KeyRepository, Side,
};
use rstest::rstest;
use sqlx::PgConnection;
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
    repositories_with_deadline(url, max_connections, None).await
}

async fn repositories_with_deadline(
    url: &str,
    max_connections: u32,
    socket_timeout: Option<Duration>,
) -> Database {
    let (endpoint, _) = interpret(WRITER_URL, url, &host_overlay(max_connections))
        .await
        .unwrap();
    Database::new(
        Pools::new(&endpoint, None).unwrap(),
        Arc::new(NoEvents),
        socket_timeout,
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
                assert_eq!(
                    team.expect("the requested team should exist").team_id,
                    team_id
                );
            }
        })
        .collect();
    reads.join_all().await;
}

async fn simple_query(connection: &mut PgConnection, sql: &'static str) -> Result<(), sqlx::Error> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the statement drives the pooler outside the repositories"
    )]
    sqlx::raw_sql(sql).execute(connection).await.map(drop)
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn operations_cut_off_while_pgbouncer_is_saturated_leave_its_server_connection_free() {
    let (postgres, token) = postgres_with_key().await;
    let pooler = Pooler::pgbouncer(PoolMode::Transaction, &postgres, 1)
        .await
        .unwrap();
    let keys = Arc::new(KeyRepository::new(
        repositories_with_deadline(
            &format!("{}?pgbouncer=true", pooler.url()),
            2,
            Some(Duration::from_millis(300)),
        )
        .await,
    ));
    assert!(keys.find(&token, Side::Writer).await.unwrap().is_some());

    let (endpoint, _) = interpret(WRITER_URL, pooler.url(), &host_overlay(1))
        .await
        .unwrap();
    let holder_pool = endpoint.pool().unwrap();
    let mut holder = holder_pool.acquire().await.unwrap();
    simple_query(&mut holder, "BEGIN; SELECT 1").await.unwrap();
    let cut_off: JoinSet<_> = (0..16)
        .map(|attempt| {
            let keys = Arc::clone(&keys);
            let token = token.clone();
            async move {
                tokio::time::sleep(Duration::from_millis(100 * attempt)).await;
                keys.find(&token, Side::Writer).await.is_err()
            }
        })
        .collect();
    assert!(cut_off.join_all().await.into_iter().all(|failed| failed));
    simple_query(&mut holder, "COMMIT").await.unwrap();

    let next = tokio::time::timeout(
        Duration::from_secs(5),
        simple_query(&mut holder, "SELECT 1"),
    )
    .await;
    assert!(
        matches!(next, Ok(Ok(()))),
        "the pooler's only server connection should be free once the cut-off operations are gone"
    );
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

#[rstest]
#[case::omitted_schema("", false, false)]
#[case::explicit_public_retained("&schema=public", false, true)]
#[case::explicit_public_reset("&schema=public", true, false)]
#[tokio::test(flavor = "multi_thread")]
async fn only_the_key_in_the_raw_query_schema_authenticates(
    #[case] schema: &str,
    #[case] reset_always: bool,
    #[case] reads_public: bool,
) {
    let (postgres, public) = postgres_with_key().await;
    configure_schema(&postgres, r#"
        CREATE SCHEMA reporting;
        CREATE TABLE reporting."LiteLLM_VerificationToken" (LIKE public."LiteLLM_VerificationToken" INCLUDING ALL);
        INSERT INTO reporting."LiteLLM_VerificationToken" (token) VALUES (repeat('b', 64));
        ALTER ROLE postgres IN DATABASE postgres SET search_path = reporting, public;
    "#).await;
    let pooler = Pooler::pgbouncer_with_reset(PoolMode::Transaction, &postgres, 1, reset_always)
        .await
        .unwrap();
    let url = format!("{}?pgbouncer=true{schema}", pooler.url());
    let keys = KeyRepository::new(repositories(&url).await);
    let reporting = "b".repeat(64);
    let (allowed, missing) = if reads_public {
        (public, reporting)
    } else {
        (reporting, public)
    };
    let found = keys.find(&allowed, Side::Writer).await.unwrap().unwrap();
    assert_eq!(found.view().token, allowed);
    assert!(keys.find(&missing, Side::Writer).await.unwrap().is_none());
}

#[rstest]
#[case::backends_reused(false)]
#[case::backends_reset(true)]
#[tokio::test(flavor = "multi_thread")]
async fn the_raw_schema_is_decided_on_one_backend_when_the_pooler_rotates_them(
    #[case] reset_always: bool,
) {
    let (postgres, public) = postgres_with_key().await;
    configure_schema(&postgres, r#"
        CREATE SCHEMA reporting;
        CREATE TABLE reporting."LiteLLM_VerificationToken" (LIKE public."LiteLLM_VerificationToken" INCLUDING ALL);
        INSERT INTO reporting."LiteLLM_VerificationToken" (token) VALUES (repeat('b', 64));
        ALTER ROLE postgres IN DATABASE postgres SET search_path = reporting, public;
    "#).await;
    let pooler =
        Pooler::pgbouncer_with_rotation(PoolMode::Transaction, &postgres, 2, reset_always, true)
            .await
            .unwrap();
    let (endpoint, _) = interpret(WRITER_URL, pooler.url(), &host_overlay(2))
        .await
        .unwrap();
    let others = endpoint.pool().unwrap();
    let (first, second) = (others.begin().await.unwrap(), others.begin().await.unwrap());
    first.commit().await.unwrap();
    second.commit().await.unwrap();

    let url = format!("{}?pgbouncer=true&schema=public", pooler.url());
    let keys = KeyRepository::new(repositories(&url).await);
    let reporting = "b".repeat(64);
    let (allowed, missing) = if reset_always {
        (reporting, public)
    } else {
        (public, reporting)
    };
    for _ in 0..4 {
        let found = keys.find(&allowed, Side::Writer).await.unwrap().unwrap();
        assert_eq!(found.view().token, allowed);
        assert!(keys.find(&missing, Side::Writer).await.unwrap().is_none());
    }
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_backend_change_keeps_the_schema_that_served_the_first_lookup() {
    let (postgres, token) = tenant_postgres().await;
    let pooler = Pooler::pgbouncer(PoolMode::Transaction, &postgres, 2)
        .await
        .unwrap();
    let url = format!("{}?schema=tenant&pgbouncer=true", pooler.url());
    let keys = KeyRepository::new(repositories_with_max_connections(&url, 1).await);
    let read = async || {
        keys.find(&token, Side::Writer)
            .await
            .unwrap()
            .map(|key| key.view().token.clone())
    };
    assert_eq!(read().await.as_ref(), Some(&token));

    let (endpoint, _) = interpret(WRITER_URL, pooler.url(), &host_overlay(1))
        .await
        .unwrap();
    let observer = endpoint.pool().unwrap();
    let mut held = observer.begin().await.unwrap();
    assert!(!search_path(&mut held).await.contains("tenant"));
    assert_eq!(read().await.as_ref(), Some(&token));
    held.rollback().await.unwrap();
}

async fn search_path(connection: &mut sqlx::PgConnection) -> String {
    use sqlx::{Executor, Row};
    connection
        .fetch_one("SHOW search_path")
        .await
        .unwrap()
        .get(0)
}

#[rstest]
#[case::session(PoolMode::Session, 6, false, (Some(15), Some(10), 25))]
#[case::transaction_reuses_backend(PoolMode::Transaction, 1, false, (Some(15), Some(10), 25))]
#[case::transaction_resets_backend(PoolMode::Transaction, 1, true, (None, None, 50))]
#[case::transaction_resets_several_backends(PoolMode::Transaction, 4, true, (None, None, 50))]
#[tokio::test(flavor = "multi_thread")]
async fn config_reads_and_request_counts_follow_their_schema(
    #[case] mode: PoolMode,
    #[case] server_connections: u16,
    #[case] reset_always: bool,
    #[case] expected: (Option<i64>, Option<i64>, i64),
) {
    let postgres = MigratedPostgres::start().await.unwrap();
    configure_schema(&postgres, r#"
        CREATE SCHEMA "Other Schema";
        CREATE SCHEMA reporting;
        ALTER ROLE postgres IN DATABASE postgres SET search_path = reporting, public;
        CREATE TABLE reporting."LiteLLM_DailyGatewayRequests" (LIKE public."LiteLLM_DailyGatewayRequests" INCLUDING ALL);
        CREATE TABLE reporting."LiteLLM_DailyGatewayFailedRequests" (LIKE public."LiteLLM_DailyGatewayFailedRequests" INCLUDING ALL);
        ALTER TABLE reporting."LiteLLM_DailyGatewayRequests" ADD CHECK (successful_requests >= 0);
        CREATE TABLE "Other Schema"."LiteLLM_Config" (LIKE public."LiteLLM_Config" INCLUDING ALL);
        CREATE TABLE "Other Schema"."LiteLLM_DailyGatewayRequests" (LIKE public."LiteLLM_DailyGatewayRequests" INCLUDING ALL);
        CREATE TABLE "Other Schema"."LiteLLM_DailyGatewayFailedRequests" (LIKE public."LiteLLM_DailyGatewayFailedRequests" INCLUDING ALL);
        ALTER TABLE "Other Schema"."LiteLLM_DailyGatewayRequests" ADD CHECK (successful_requests >= 0);
        INSERT INTO public."LiteLLM_Config" (param_name, reload_revision) VALUES ('scope', 11);
        INSERT INTO "Other Schema"."LiteLLM_Config" (param_name, reload_revision) VALUES ('scope', 22);
    "#).await;
    let pooler = Pooler::pgbouncer_with_reset(mode, &postgres, server_connections, reset_always)
        .await
        .unwrap();
    let (endpoint, _) = interpret(WRITER_URL, pooler.url(), &host_overlay(2))
        .await
        .unwrap();
    let observer_pool = endpoint.pool().unwrap();
    let mut observer = observer_pool.acquire().await.unwrap();
    let original = search_path(&mut observer).await;
    let scoped = repositories(&format!(
        "{}?pgbouncer=true&schema=Other%20Schema",
        pooler.url()
    ))
    .await;
    let rows = ConfigRepository::new(scoped)
        .find_many(&["scope".into()])
        .await
        .unwrap();
    assert_eq!(rows.first().map(|row| row.reload_revision), Some(22));
    assert_eq!(search_path(&mut observer).await, original);
    let config =
        ConfigRepository::new(repositories(&format!("{}?pgbouncer=true", pooler.url())).await);
    let rows = config.find_many(&["scope".into()]).await.unwrap();
    assert_eq!(rows.first().map(|row| row.reload_revision), Some(11));
    let run = async |params: &str, revision: i64, successes: i64| {
        let db = repositories(&format!("{}?pgbouncer=true{params}", pooler.url())).await;
        let config = ConfigRepository::new(db.clone());
        let counts = GatewayRequestRepository::new(db);
        let count = |successful_requests| GatewayRequestCount {
            date: "2026-01-01".into(),
            category: Category::Llm,
            route: "/scope".into(),
            status_code: 200,
            successful_requests,
            failed_requests: 0,
        };
        if revision == 22 {
            assert!(counts.increment(&[count(-1)]).await.is_err());
        }
        for _ in 0..5 {
            let rows = config.find_many(&["scope".into()]).await.unwrap();
            assert_eq!(
                rows.iter()
                    .map(|row| row.reload_revision)
                    .collect::<Vec<_>>(),
                [revision]
            );
            counts.increment(&[count(successes)]).await.unwrap();
        }
    };
    tokio::join!(
        run("&schema=Other%20Schema", 22, 2),
        run("&schema=public", 11, 3),
        run("", 11, 5)
    );
    #[expect(clippy::disallowed_methods, reason = "Reads the fixture schemas independently of the repository")]
    let totals: (Option<i64>, Option<i64>, i64) = sqlx::query_as(r#"SELECT
        (SELECT successful_requests FROM public."LiteLLM_DailyGatewayRequests" WHERE route = '/scope'),
        (SELECT successful_requests FROM "Other Schema"."LiteLLM_DailyGatewayRequests" WHERE route = '/scope'),
        (SELECT successful_requests FROM reporting."LiteLLM_DailyGatewayRequests" WHERE route = '/scope')"#)
        .fetch_one(postgres.pool()).await.unwrap();
    assert_eq!(totals, expected);
    assert_eq!(search_path(&mut observer).await, original);
}
