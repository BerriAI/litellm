use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use litellm_db_migrate::{
    Connector, DbError, Error, MigrationSource, Session, SqlState, SqlxConnector, SqlxSession,
    TRANSACTION_ROLLED_BACK_LOG, Target, WriterRoute, deploy, recover,
};
use litellm_db_testing::EmptyPostgres;
use rstest::rstest;
use sha2::{Digest, Sha256};

const TIMEOUT: Duration = Duration::from_secs(60);

struct Database {
    postgres: EmptyPostgres,
    connector: SqlxConnector,
}

impl Database {
    async fn start() -> Self {
        let postgres = EmptyPostgres::start().await.unwrap();
        let connector = SqlxConnector::new(postgres.url().parse().unwrap());
        Self {
            postgres,
            connector,
        }
    }

    async fn session(&self) -> SqlxSession {
        self.connector.coordinator().await.unwrap()
    }

    async fn rows(&self, sql: &str) -> Vec<Vec<Option<String>>> {
        self.session().await.query(sql, &[]).await.unwrap()
    }

    async fn run(&self, sql: &str) {
        self.session().await.batch(sql).await.unwrap();
    }
}

/// A writer that lost the startup settings the engine asked for, as behind a pooler.
struct WithoutRoute(SqlxConnector);

impl Connector for WithoutRoute {
    type Session = SqlxSession;

    async fn coordinator(&self) -> Result<SqlxSession, DbError> {
        self.0.coordinator().await
    }

    async fn writer(&self, _: &WriterRoute) -> Result<SqlxSession, DbError> {
        self.0.coordinator().await
    }
}

/// The migrations a test ships, held in memory.
#[derive(Clone)]
struct Scripts(BTreeMap<String, String>);

impl Scripts {
    fn new(scripts: &[(&str, &str)]) -> Self {
        Self(
            scripts
                .iter()
                .map(|(name, sql)| ((*name).to_owned(), (*sql).to_owned()))
                .collect(),
        )
    }

    /// The same migrations with `name` added or its SQL replaced, as the next build ships them.
    fn with(&self, name: &str, sql: &str) -> Self {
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

fn target(schema: &str) -> Target<'_> {
    Target {
        schema,
        lock_timeout: TIMEOUT,
    }
}

fn row(values: &[Option<&str>]) -> Vec<Option<String>> {
    values
        .iter()
        .map(|value| value.map(str::to_owned))
        .collect()
}

fn checksum(sql: &str) -> String {
    hex::encode(Sha256::digest(sql))
}

#[rstest]
#[tokio::test]
async fn applies_pending_migrations_once_in_name_order() {
    let database = Database::start().await;
    let a = "CREATE TABLE a (id int PRIMARY KEY);";
    let b = "CREATE TABLE b (a_id int REFERENCES a (id));";
    let scripts = Scripts::new(&[("020_b", b), ("010_a", a)]);

    let first = deploy(&database.connector, &scripts, &target("public"), TIMEOUT).await;
    let second = deploy(&database.connector, &scripts, &target("public"), TIMEOUT).await;

    assert_eq!((first.unwrap(), second.unwrap()), (2, 0));
    assert_eq!(
        database
            .rows(
                "SELECT migration_name, checksum, applied_steps_count::text, logs,
                (finished_at IS NOT NULL AND rolled_back_at IS NULL)::text FROM _prisma_migrations ORDER BY started_at"
            )
            .await,
        [
            row(&[Some("010_a"), Some(&checksum(a)), Some("1"), None, Some("true")]),
            row(&[Some("020_b"), Some(&checksum(b)), Some("1"), None, Some("true")]),
        ]
    );
}

#[rstest]
#[tokio::test]
async fn stops_at_a_failed_migration_until_an_operator_resolves_it() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[
        ("010_a", "CREATE TABLE a (id int);"),
        ("020_bad", "INSERT INTO missing VALUES (1);"),
        ("030_c", "CREATE TABLE c (id int);"),
    ]);
    let target = target("public");

    let failed = deploy(&database.connector, &scripts, &target, TIMEOUT).await;
    let Err(Error::MigrationFailed { name, source }) = failed else {
        panic!("expected the migration to fail, got {failed:?}");
    };
    assert_eq!(
        (name.as_str(), source.sqlstate),
        ("020_bad", Some(SqlState::Other("42P01".into())))
    );
    assert_eq!(
        database.rows("SELECT to_regclass('c')::text").await,
        [[None]]
    );

    let blocked = deploy(&database.connector, &scripts, &target, TIMEOUT).await;
    let Err(Error::Unfinished { name, logs, .. }) = blocked else {
        panic!("expected the unfinished attempt to block, got {blocked:?}");
    };
    assert_eq!(name, "020_bad");
    assert!(logs.starts_with(TRANSACTION_ROLLED_BACK_LOG), "{logs}");

    database.run("UPDATE _prisma_migrations SET rolled_back_at = now() WHERE migration_name = '020_bad' AND finished_at IS NULL").await;
    let scripts = scripts.with("020_bad", "CREATE TABLE missing (id int);");
    assert_eq!(
        deploy(&database.connector, &scripts, &target, TIMEOUT)
            .await
            .unwrap(),
        2
    );
}

#[rstest]
#[tokio::test]
async fn retries_a_migration_that_timed_out_waiting_for_a_lock() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_a", "CREATE TABLE a (id int);")]);
    let target = target("public");
    deploy(&database.connector, &scripts, &target, TIMEOUT)
        .await
        .unwrap();
    let scripts = scripts.with(
        "020_b",
        "SET LOCAL lock_timeout = '200ms'; ALTER TABLE a ADD COLUMN b int;",
    );
    let mut holder = database.session().await;
    holder
        .batch("BEGIN; LOCK TABLE a IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();

    let failed = deploy(&database.connector, &scripts, &target, TIMEOUT).await;
    holder.batch("ROLLBACK").await.unwrap();

    assert!(
        matches!(&failed, Err(Error::MigrationFailed { source, .. }) if source.sqlstate == Some(SqlState::LockNotAvailable)),
        "{failed:?}"
    );
    assert_eq!(
        deploy(&database.connector, &scripts, &target, TIMEOUT)
            .await
            .unwrap(),
        1
    );
}

#[rstest]
#[tokio::test]
async fn refuses_a_finished_migration_whose_sql_changed() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_a", "CREATE TABLE a (id int);")]);
    let target = target("public");
    deploy(&database.connector, &scripts, &target, TIMEOUT)
        .await
        .unwrap();
    let scripts = scripts.with("010_a", "CREATE TABLE a (id bigint);");

    let refused = deploy(&database.connector, &scripts, &target, TIMEOUT).await;

    assert!(
        matches!(&refused, Err(Error::UnrecognizedChecksum { name, recorded, .. })
            if name == "010_a" && *recorded == checksum("CREATE TABLE a (id int);")),
        "{refused:?}"
    );
}

#[rstest]
#[tokio::test]
async fn refuses_an_existing_schema_until_an_operator_records_its_baseline() {
    let database = Database::start().await;
    database.run("CREATE TABLE a (id int)").await;
    let scripts = Scripts::new(&[
        ("010_a", "CREATE TABLE a (id int);"),
        ("020_b", "CREATE TABLE b (id int);"),
    ]);
    let target = target("public");

    let refused = deploy(&database.connector, &scripts, &target, TIMEOUT).await;
    assert!(
        matches!(&refused, Err(Error::ExistingSchema { schema }) if schema == "public"),
        "{refused:?}"
    );

    database.run(&format!(
        "CREATE TABLE _prisma_migrations (id varchar(36) PRIMARY KEY, checksum varchar(64) NOT NULL,
         finished_at timestamptz, migration_name varchar(255) NOT NULL, logs text, rolled_back_at timestamptz,
         started_at timestamptz NOT NULL DEFAULT now(), applied_steps_count integer NOT NULL DEFAULT 0);
         INSERT INTO _prisma_migrations (id, checksum, migration_name, finished_at) VALUES ('a', '{}', '010_a', now())",
        checksum("CREATE TABLE a (id int);")
    )).await;
    assert_eq!(
        deploy(&database.connector, &scripts, &target, TIMEOUT)
            .await
            .unwrap(),
        1
    );
}

#[rstest]
#[tokio::test]
async fn builds_concurrent_indexes_outside_a_transaction() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[
        ("010_t", "CREATE TABLE t (c int);"),
        ("020_t_c_idx", "CREATE INDEX CONCURRENTLY t_c_idx ON t (c);"),
    ]);

    let applied = deploy(&database.connector, &scripts, &target("public"), TIMEOUT).await;

    assert_eq!(applied.unwrap(), 2);
    assert_eq!(
        database
            .rows("SELECT indisvalid::text FROM pg_index WHERE indexrelid = 't_c_idx'::regclass")
            .await,
        [[Some("true".to_owned())]]
    );
}

#[rstest]
#[tokio::test]
async fn migrates_the_configured_schema() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_item", "CREATE TABLE item (id int);")]);

    deploy(&database.connector, &scripts, &target("tenant"), TIMEOUT)
        .await
        .unwrap();

    assert_eq!(
        database
            .rows(
                "SELECT to_regclass('tenant.item')::text, to_regclass('public.item')::text,
                (SELECT migration_name FROM tenant._prisma_migrations)"
            )
            .await,
        [row(&[Some("tenant.item"), None, Some("010_item")])]
    );
}

#[rstest]
#[tokio::test]
async fn guards_a_writer_that_lost_its_search_path() {
    let database = Database::start().await;
    let connector = WithoutRoute(database.connector.clone());
    let scripts = Scripts::new(&[("010_item", "CREATE TABLE item (id int);")]);
    let target = target("tenant");
    deploy(&connector, &scripts, &target, TIMEOUT)
        .await
        .unwrap();
    let scripts = scripts.with("020_commit", "CREATE TABLE other (id int); COMMIT;");

    let first = deploy(&connector, &scripts, &target, TIMEOUT).await;
    let retried = deploy(&connector, &scripts, &target, TIMEOUT).await;

    assert_eq!(
        database
            .rows("SELECT to_regclass('tenant.item')::text")
            .await,
        [[Some("tenant.item".to_owned())]]
    );
    assert!(
        matches!(first, Err(Error::UnpinnedSchema { .. })),
        "{first:?}"
    );
    assert!(
        matches!(retried, Err(Error::UnpinnedSchema { .. })),
        "{retried:?}"
    );
    assert_eq!(
        database
            .rows("SELECT to_regclass('tenant.other')::text")
            .await,
        [[None]]
    );
}

#[rstest]
#[tokio::test]
async fn gives_up_while_another_deploy_holds_the_lock() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_a", "CREATE TABLE a (id int);")]);
    let mut holder = database.session().await;
    holder
        .batch("BEGIN; SELECT pg_advisory_xact_lock(72707369)")
        .await
        .unwrap();
    let target = Target {
        lock_timeout: Duration::from_secs(1),
        ..target("public")
    };

    let waited = deploy(&database.connector, &scripts, &target, TIMEOUT).await;

    assert!(
        matches!(waited, Err(Error::LockTimeout { .. })),
        "{waited:?}"
    );
}

#[rstest]
#[tokio::test]
async fn reports_a_missing_database() {
    let database = Database::start().await;
    let (server, _) = database.postgres.url().rsplit_once('/').unwrap();
    let url = format!("{server}/absent");
    let scripts = Scripts::new(&[]);

    let missing = deploy(
        &SqlxConnector::new(url.parse().unwrap()),
        &scripts,
        &target("public"),
        TIMEOUT,
    )
    .await;

    assert!(
        matches!(missing, Err(Error::MissingDatabase(_))),
        "{missing:?}"
    );
}

#[rstest]
#[tokio::test]
async fn reports_an_unreachable_server_as_a_connection_failure() {
    let scripts = Scripts::new(&[]);
    let connector = SqlxConnector::new("postgres://postgres@127.0.0.1:1/postgres".parse().unwrap());

    let unreachable = deploy(&connector, &scripts, &target("public"), TIMEOUT).await;

    assert!(
        matches!(unreachable, Err(Error::Connection(_))),
        "{unreachable:?}"
    );
}

#[rstest]
#[tokio::test]
async fn recovers_only_an_attempt_whose_sql_committed() {
    let database = Database::start().await;
    let committed = "CREATE TABLE a (id int);";
    let scripts = Scripts::new(&[("010_a", committed), ("020_b", "CREATE TABLE b (id int);")]);
    let target = target("public");
    database
        .run(&format!(
            "CREATE TABLE a (id int);
            CREATE TABLE _prisma_migrations (id varchar(36) PRIMARY KEY NOT NULL, checksum varchar(64) NOT NULL,
            finished_at timestamptz, migration_name varchar(255) NOT NULL, logs text, rolled_back_at timestamptz,
            started_at timestamptz NOT NULL DEFAULT now(), applied_steps_count integer NOT NULL DEFAULT 0);
            INSERT INTO _prisma_migrations (id, checksum, migration_name, started_at, applied_steps_count)
            VALUES ('a', '{}', '010_a', '2026-01-01 00:00:00+00', 1),
            ('b', '{}', '020_b', '2026-01-02 00:00:00+00', 0)",
            checksum(committed),
            checksum("CREATE TABLE b (id int);")
        ))
        .await;
    let settle = |name, started_at| {
        recover(
            &database.connector,
            &scripts,
            &target,
            name,
            Some(started_at),
            false,
        )
    };

    let finished = settle("010_a", "2026-01-01 00:00:00.000000+00:00")
        .await
        .unwrap();
    let unproven = settle("020_b", "2026-01-02 00:00:00.000000+00:00")
        .await
        .unwrap();
    let blocked = deploy(&database.connector, &scripts, &target, TIMEOUT).await;

    assert_eq!((finished, unproven), (true, false));
    assert!(
        matches!(&blocked, Err(Error::Unfinished { name, .. }) if name == "020_b"),
        "{blocked:?}"
    );
}

#[rstest]
#[tokio::test]
async fn a_statement_past_the_deadline_is_cancelled_and_its_attempt_retried() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[(
        "010_slow",
        "CREATE TABLE journal (id int); SELECT pg_sleep(60);",
    )]);

    let timed_out = deploy(
        &database.connector,
        &scripts,
        &target("public"),
        Duration::from_secs(1),
    )
    .await;
    let scripts = scripts.with("010_slow", "CREATE TABLE journal (id int);");
    let retried = deploy(&database.connector, &scripts, &target("public"), TIMEOUT).await;

    assert!(
        matches!(&timed_out, Err(Error::MigrationFailed { source, .. }) if source.sqlstate == Some(SqlState::QueryCanceled)),
        "{timed_out:?}"
    );
    assert_eq!(retried.unwrap(), 1);
}

#[rstest]
#[tokio::test]
async fn a_concurrent_index_build_past_the_deadline_is_cancelled_on_the_server() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_t", "CREATE TABLE t (c int);")]);
    deploy(&database.connector, &scripts, &target("public"), TIMEOUT)
        .await
        .unwrap();
    let scripts = scripts.with("020_t_c_idx", "CREATE INDEX CONCURRENTLY t_c_idx ON t (c);");
    let mut holder = database.session().await;
    holder
        .batch("BEGIN; LOCK TABLE t IN SHARE UPDATE EXCLUSIVE MODE")
        .await
        .unwrap();

    let blocked = deploy(
        &database.connector,
        &scripts,
        &target("public"),
        Duration::from_secs(2),
    )
    .await;
    let still_running = database
        .rows("SELECT pid::text FROM pg_stat_activity WHERE state = 'active' AND query LIKE '/*litellm-migration:%'")
        .await;
    holder.batch("ROLLBACK").await.unwrap();

    assert!(
        matches!(&blocked, Err(Error::MigrationFailed { name, source }) if name == "020_t_c_idx" && source.sqlstate == Some(SqlState::QueryCanceled)),
        "{blocked:?}"
    );
    assert!(still_running.is_empty(), "{still_running:?}");
}

#[rstest]
#[case::concurrent_index(
    "CREATE INDEX CONCURRENTLY probe_idx ON probe (id)",
    "SELECT indisvalid::text FROM pg_index WHERE indexrelid = 'probe_idx'::regclass"
)]
#[case::explicit_commit(
    "INSERT INTO probe VALUES (1); COMMIT;",
    "SELECT (count(*) = 1)::text FROM probe"
)]
#[tokio::test]
async fn interrupted_completion_does_not_replay_independently_committed_sql(
    #[case] sql: &str,
    #[case] verify: &str,
) {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_probe", "CREATE TABLE probe (id int)")]);
    let target = target("public");
    deploy(&database.connector, &scripts, &target, TIMEOUT)
        .await
        .unwrap();
    database
        .run(
            "CREATE FUNCTION interrupt_finish() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN RETURN NULL; END $$;
        CREATE TRIGGER interrupt_finish BEFORE UPDATE ON _prisma_migrations FOR EACH ROW
        WHEN (NEW.finished_at IS NOT NULL) EXECUTE FUNCTION interrupt_finish()",
        )
        .await;
    let scripts = scripts.with("020_change", sql);
    let interrupted = deploy(&database.connector, &scripts, &target, TIMEOUT).await;
    assert!(
        matches!(interrupted, Err(Error::Ledger(_))),
        "{interrupted:?}"
    );
    database
        .run("DROP TRIGGER interrupt_finish ON _prisma_migrations")
        .await;
    assert!(
        recover(
            &database.connector,
            &scripts,
            &target,
            "020_change",
            None,
            false
        )
        .await
        .unwrap()
    );
    assert_eq!(
        deploy(&database.connector, &scripts, &target, TIMEOUT)
            .await
            .unwrap(),
        0
    );
    assert_eq!(database.rows(verify).await, [[Some("true".to_owned())]]);
}
