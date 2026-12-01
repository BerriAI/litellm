use std::{future::Future, sync::Arc, time::Duration};

use litellm_db_migrate::{
    Connector, DbError, Error, Maintenance, MigrationSource, Session, SqlxConnector, SqlxSession,
    Startup, WriterRoute, deploy, run_startup,
};
use litellm_tracing::{Logger, Metadata, Record, Sink};
use parking_lot::Mutex;
use rstest::rstest;
use sqlx::postgres::PgConnectOptions;

mod support;

use support::{Database, Scripts, TIMEOUT, checksum, target};

#[derive(Clone, Default)]
struct Warnings(Arc<Mutex<Vec<String>>>);

impl Sink for Warnings {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target().starts_with("litellm_db_migrate")
            && *metadata.level() <= litellm_tracing::Level::WARN
    }

    fn emit(&self, record: &Record) {
        self.0.lock().push(record.message.clone());
    }
}

impl Warnings {
    async fn capture<T>(&self, run: impl Future<Output = T>) -> T {
        Logger::new(self.clone()).instrument(run).await
    }

    fn any(&self, predicate: impl Fn(&str) -> bool) -> bool {
        self.0.lock().iter().any(|message| predicate(message))
    }
}

fn startup(schema: &str) -> Startup<'_> {
    Startup {
        retry_pause: Duration::ZERO..=Duration::ZERO,
        ..Startup::new(target(schema), TIMEOUT)
    }
}

async fn run(connector: &SqlxConnector, scripts: &impl MigrationSource) -> Result<bool, Error> {
    run_startup(connector, scripts, &startup("public")).await
}

#[rstest]
#[tokio::test]
async fn creates_a_missing_database_and_migrates_it() {
    let database = Database::start().await;
    let connector = SqlxConnector::new(absent(&database));
    let scripts = Scripts::new(&[("010_a", "CREATE TABLE a (id int);")]);

    let migrated = run(&connector, &scripts).await;

    assert!(matches!(migrated, Ok(true)), "{migrated:?}");
    let mut session = connector.coordinator().await.unwrap();
    let tables = session
        .query("SELECT to_regclass('public.a')::text", &[])
        .await
        .unwrap();
    assert_eq!(tables, vec![vec![Some("a".to_owned())]]);
}

fn absent(database: &Database) -> PgConnectOptions {
    database
        .postgres
        .url()
        .parse::<PgConnectOptions>()
        .unwrap()
        .database("absent")
}

#[rstest]
#[tokio::test]
async fn replicas_starting_together_create_the_missing_database_once() {
    let database = Database::start().await;
    let connector = SqlxConnector::new(absent(&database));
    let scripts = Scripts::new(&[("010_a", "CREATE TABLE a (id int);")]);

    let (first, second) = tokio::join!(run(&connector, &scripts), run(&connector, &scripts));

    assert!(
        matches!((&first, &second), (Ok(true), Ok(true))),
        "{first:?} {second:?}"
    );
}

#[rstest]
#[tokio::test]
async fn a_role_that_may_not_create_databases_stops_startup_with_the_server_reason() {
    let database = Database::start().await;
    database
        .run("CREATE ROLE limited LOGIN PASSWORD 'limited' NOCREATEDB")
        .await;
    let connector = SqlxConnector::new(absent(&database).username("limited").password("limited"));

    let stopped = run(&connector, &Scripts::new(&[])).await;

    let Err(error @ Error::CreateDatabase { .. }) = stopped else {
        panic!("{stopped:?}");
    };
    assert_eq!(
        litellm_error::Report::new(&error).to_string(),
        "could not create the missing database absent: permission denied to create database"
    );
}

/// Reports a database name other than the one it connects to, so creating "its" database never helps.
struct Misnamed(SqlxConnector);

impl Connector for Misnamed {
    type Session = SqlxSession;

    async fn coordinator(&self) -> Result<SqlxSession, DbError> {
        self.0.coordinator().await
    }

    async fn writer(&self, route: &WriterRoute) -> Result<SqlxSession, DbError> {
        self.0.writer(route).await
    }
}

impl Maintenance for Misnamed {
    fn database(&self) -> &str {
        "postgres"
    }

    async fn maintenance(&self, database: &str) -> Result<SqlxSession, DbError> {
        self.0.maintenance(database).await
    }
}

#[rstest]
#[tokio::test]
async fn a_database_still_missing_after_creating_it_stops_startup() {
    let database = Database::start().await;
    let connector = Misnamed(SqlxConnector::new(absent(&database)));

    let stopped = run_startup(&connector, &Scripts::new(&[]), &startup("public")).await;

    assert!(
        matches!(stopped, Err(Error::MissingDatabase(_))),
        "{stopped:?}"
    );
}

#[rstest]
#[tokio::test]
async fn warns_when_a_newer_build_migrated_the_database() {
    let database = Database::start().await;
    let older = Scripts::new(&[("20260101000000_a", "CREATE TABLE a (id int);")]);
    let newer = older.with("20260301000000_new", "CREATE TABLE n (id int);");
    deploy(&database.connector, &newer, &target("public"), TIMEOUT)
        .await
        .unwrap();
    let warnings = Warnings::default();

    let migrated = warnings.capture(run(&database.connector, &older)).await;

    assert!(matches!(migrated, Ok(true)), "{migrated:?}");
    assert!(
        warnings.any(|message| message
            .starts_with("Database has 1 migration(s) applied that are NEWER")
            && message.ends_with("Unknown: 20260301000000_new")),
        "{:?}",
        warnings.0.lock()
    );
}

#[rstest]
#[tokio::test]
async fn recovers_an_unfinished_migration_whose_sql_committed_and_continues() {
    let database = Database::start().await;
    let committed = "CREATE TABLE a (id int);";
    let scripts = Scripts::new(&[("010_a", committed), ("020_b", "CREATE TABLE b (id int);")]);
    database
        .run(&format!(
            "CREATE TABLE a (id int);
            CREATE TABLE _prisma_migrations (id varchar(36) PRIMARY KEY NOT NULL, checksum varchar(64) NOT NULL,
            finished_at timestamptz, migration_name varchar(255) NOT NULL, logs text, rolled_back_at timestamptz,
            started_at timestamptz NOT NULL DEFAULT now(), applied_steps_count integer NOT NULL DEFAULT 0);
            INSERT INTO _prisma_migrations (id, checksum, migration_name, started_at, applied_steps_count)
            VALUES ('a', '{}', '010_a', '2026-01-01 00:00:00+00', 1)",
            checksum(committed)
        ))
        .await;

    let migrated = run(&database.connector, &scripts).await;

    assert!(matches!(migrated, Ok(true)), "{migrated:?}");
    assert_eq!(
        database
            .rows("SELECT migration_name::text FROM _prisma_migrations WHERE finished_at IS NOT NULL ORDER BY 1")
            .await,
        vec![vec![Some("010_a".to_owned())], vec![Some("020_b".to_owned())]]
    );
}

#[rstest]
#[tokio::test]
async fn an_unfinished_migration_that_cannot_be_proven_stops_startup_with_instructions() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_a", "CREATE TABLE a (id int);")]);
    database
        .run(&format!(
            "CREATE TABLE _prisma_migrations (id varchar(36) PRIMARY KEY NOT NULL, checksum varchar(64) NOT NULL,
            finished_at timestamptz, migration_name varchar(255) NOT NULL, logs text, rolled_back_at timestamptz,
            started_at timestamptz NOT NULL DEFAULT now(), applied_steps_count integer NOT NULL DEFAULT 0);
            INSERT INTO _prisma_migrations (id, checksum, migration_name, started_at, applied_steps_count, logs)
            VALUES ('a', '{}', '010_a', '2026-01-01 00:00:00+00', 0, 'writer died')",
            checksum("CREATE TABLE a (id int);")
        ))
        .await;

    let stopped = run(&database.connector, &scripts).await;

    let Err(error @ Error::UnverifiedCompletion { .. }) = stopped else {
        panic!("{stopped:?}");
    };
    let message = error.to_string();
    assert!(
        message.contains("The `010_a` migration started at") && message.contains("writer died"),
        "{message}"
    );
}

#[rstest]
#[tokio::test]
async fn a_permission_failure_stops_startup_without_retrying() {
    let database = Database::start().await;
    database
        .run("CREATE ROLE limited NOLOGIN; REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        .await;
    let scripts = Scripts::new(&[(
        "010_a",
        "SET LOCAL ROLE limited; CREATE TABLE public.a (id int);",
    )]);

    let stopped = run(&database.connector, &scripts).await;

    let Err(error @ Error::PermissionDenied { .. }) = stopped else {
        panic!("{stopped:?}");
    };
    assert!(
        litellm_error::Report::new(&error)
            .to_string()
            .starts_with("Database migration failed due to insufficient permissions. Migration 010_a failed (42501): permission denied"),
        "{error}"
    );
}

#[rstest]
#[tokio::test]
async fn names_the_lock_holder_each_time_a_migration_waits_out_its_lock_timeout() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_a", r#"CREATE TABLE "LiteLLM_Held" (id int);"#)]);
    run(&database.connector, &scripts).await.unwrap();
    let scripts = scripts.with(
        "020_b",
        r#"SET LOCAL lock_timeout = '100ms'; ALTER TABLE "LiteLLM_Held" ADD COLUMN b int;"#,
    );
    let mut holder = database.session().await;
    holder
        .batch("SET application_name = 'lock_holder'; BEGIN; LOCK TABLE \"LiteLLM_Held\" IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();
    let warnings = Warnings::default();

    let stopped = warnings.capture(run(&database.connector, &scripts)).await;
    holder.batch("ROLLBACK").await.unwrap();

    assert!(
        matches!(stopped, Err(Error::NoProgress { attempts: 4 })),
        "{stopped:?}"
    );
    let named = warnings
        .0
        .lock()
        .iter()
        .filter(|message| {
            message.starts_with(
                "Migration 020_b timed out waiting for a lock on LiteLLM_Held held by pid",
            ) && message.contains("mode AccessExclusiveLock")
                && message.contains("application lock_holder")
        })
        .count();
    assert_eq!(named, 4);
    let retried = warnings
        .0
        .lock()
        .iter()
        .filter(|message| {
            message.starts_with("Retrying migration 020_b after PostgreSQL error 55P03: canceling statement due to lock timeout")
        })
        .count();
    assert_eq!(retried, 4);
    assert!(run(&database.connector, &scripts).await.unwrap());
}
