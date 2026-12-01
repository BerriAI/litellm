use std::time::Duration;

use litellm_db_migrate::{
    BuildSettings, Connector, REQUEST_LOG_INDEXES, RequestLogIndex, Session, SqlxConnector,
    apply_replica_identity_full, build_all_request_log_indexes, build_request_log_indexes,
    is_inert_migration, repair_invalid_indexes,
};
use litellm_db_testing::{MigratedPostgres, PRISMA_MIGRATIONS_DIR};
use rstest::rstest;

mod support;

use support::{Database, TIMEOUT};

const SPEND_LOGS: &str = r#"("request_id" text NOT NULL, "api_key" text, "startTime" timestamp(3) NOT NULL,
    "litellm_call_id" text, "session_id" text)"#;
const LOCK_KEY: &str = "7812739710205912882";

async fn database(setup: &str) -> Database {
    let database = Database::start().await;
    database.run(setup).await;
    database
}

async fn valid_indexes(database: &Database) -> Vec<String> {
    database
        .rows(
            "SELECT c.relname::text FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid \
             WHERE x.indisvalid AND c.relname LIKE 'LiteLLM\\_%\\_idx%' ORDER BY 1",
        )
        .await
        .into_iter()
        .filter_map(|row| row.into_iter().next().flatten())
        .collect()
}

async fn build(database: &Database) -> bool {
    build_request_log_indexes(
        &database.connector,
        "public",
        &spend_log_indexes(),
        settings(),
    )
    .await
}

fn spend_log_indexes() -> Vec<RequestLogIndex> {
    REQUEST_LOG_INDEXES
        .into_iter()
        .filter(|index| index.table == "LiteLLM_SpendLogs")
        .collect()
}

fn settings() -> BuildSettings {
    BuildSettings {
        ddl_lock_attempts: 2,
        lock_handover: Duration::ZERO,
        ..BuildSettings::new(TIMEOUT)
    }
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

const SPEND_LOG_INDEX_NAMES: [&str; 4] = [
    "LiteLLM_SpendLogs_api_key_startTime_idx",
    "LiteLLM_SpendLogs_litellm_call_id_idx",
    "LiteLLM_SpendLogs_session_id_idx",
    "LiteLLM_SpendLogs_startTime_request_id_idx",
];

#[rstest]
#[tokio::test]
async fn builds_every_missing_index_on_a_plain_table_once() {
    let database = database(&format!(r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS}"#)).await;

    let first = build(&database).await;
    let oids = database.rows("SELECT oid::text FROM pg_class WHERE relname LIKE 'LiteLLM\\_SpendLogs\\_%' ORDER BY 1").await;
    let second = build(&database).await;

    assert!(first && second);
    assert_eq!(
        valid_indexes(&database).await,
        names(&SPEND_LOG_INDEX_NAMES)
    );
    assert_eq!(
        database.rows("SELECT oid::text FROM pg_class WHERE relname LIKE 'LiteLLM\\_SpendLogs\\_%' ORDER BY 1").await,
        oids
    );
}

#[rstest]
#[tokio::test]
async fn builds_each_partition_and_attaches_it_including_nested_partitions() {
    let database = database(&format!(
        r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS} PARTITION BY RANGE ("startTime");
        CREATE TABLE "LiteLLM_SpendLogs_p2026_01" PARTITION OF "LiteLLM_SpendLogs"
            FOR VALUES FROM ('2026-01-01') TO ('2026-02-01');
        CREATE TABLE "LiteLLM_SpendLogs_p2026_02" PARTITION OF "LiteLLM_SpendLogs"
            FOR VALUES FROM ('2026-02-01') TO ('2026-03-01') PARTITION BY RANGE ("startTime");
        CREATE TABLE "LiteLLM_SpendLogs_p2026_02_a" PARTITION OF "LiteLLM_SpendLogs_p2026_02"
            FOR VALUES FROM ('2026-02-01') TO ('2026-03-01');
        INSERT INTO "LiteLLM_SpendLogs" VALUES ('a', 'sk-1', '2026-01-05', 'call-a', 's'),
            ('b', 'sk-2', '2026-02-05', 'call-b', 's')"#
    ))
    .await;

    let built = build(&database).await;

    assert!(built);
    let parents = database
        .rows(
            "SELECT c.relname::text FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid \
             JOIN pg_class t ON t.oid = x.indrelid WHERE x.indisvalid AND t.relname = 'LiteLLM_SpendLogs' ORDER BY 1",
        )
        .await;
    assert_eq!(parents.len(), SPEND_LOG_INDEX_NAMES.len());
    let attached = database
        .rows(
            "SELECT count(*)::text FROM pg_inherits i JOIN pg_index x ON x.indexrelid = i.inhrelid \
             JOIN pg_class t ON t.oid = x.indrelid WHERE t.relname = 'LiteLLM_SpendLogs_p2026_02_a' AND x.indisvalid",
        )
        .await;
    assert_eq!(attached, [[Some(SPEND_LOG_INDEX_NAMES.len().to_string())]]);
}

const PARTITIONED: &str = r#"CREATE TABLE "LiteLLM_SpendLogs" ("request_id" text NOT NULL, "api_key" text,
    "startTime" timestamp(3) NOT NULL, "litellm_call_id" text, "session_id" text) PARTITION BY RANGE ("startTime");
    CREATE TABLE "LiteLLM_SpendLogs_p2026_08" PARTITION OF "LiteLLM_SpendLogs"
        FOR VALUES FROM ('2026-08-01') TO ('2026-09-01')"#;
const CALL_ID_CHILD: &str = "LiteLLM_SpendLogs_p2026_08_litellm_call_id_idx";

#[rstest]
#[tokio::test]
async fn leaves_the_parent_index_to_the_next_run_while_an_open_write_keeps_its_lock() {
    let database = database(PARTITIONED).await;
    let mut writer = database.session().await;
    writer
        .batch(
            r#"BEGIN; INSERT INTO "LiteLLM_SpendLogs" ("request_id", "startTime") VALUES ('open', '2026-08-15')"#,
        )
        .await
        .unwrap();

    let blocked = build(&database).await;
    let parents = valid_indexes(&database).await;
    writer.batch("COMMIT").await.unwrap();
    let built = build(&database).await;

    assert_eq!((blocked, built), (false, true));
    assert!(
        parents
            .iter()
            .all(|name| name.starts_with("LiteLLM_SpendLogs_p2026_08_"))
    );
    assert_eq!(
        valid_indexes(&database).await.len(),
        2 * SPEND_LOG_INDEX_NAMES.len()
    );
}

#[rstest]
#[tokio::test]
async fn leaves_the_attach_to_the_next_run_while_a_reader_holds_the_child_index() {
    let database = database(&format!(
        r#"{PARTITIONED};
        CREATE INDEX "LiteLLM_SpendLogs_litellm_call_id_idx" ON ONLY "LiteLLM_SpendLogs" ("litellm_call_id");
        CREATE INDEX "{CALL_ID_CHILD}" ON "LiteLLM_SpendLogs_p2026_08" ("litellm_call_id")"#
    ))
    .await;
    let mut reader = database.session().await;
    reader
        .batch(
            r#"BEGIN; SET LOCAL enable_seqscan = off;
            SELECT count(*) FROM "LiteLLM_SpendLogs_p2026_08" WHERE "litellm_call_id" IS NULL"#,
        )
        .await
        .unwrap();
    assert_eq!(
        database
            .rows(&format!(
                "SELECT count(*)::text FROM pg_locks WHERE relation = to_regclass('\"{CALL_ID_CHILD}\"') \
                 AND mode = 'AccessShareLock' AND granted"
            ))
            .await,
        [[Some("1".to_owned())]]
    );

    let blocked = build(&database).await;
    reader.batch("COMMIT").await.unwrap();
    let built = build(&database).await;

    assert_eq!((blocked, built), (false, true));
    assert_eq!(
        database
            .rows(&format!(
                "SELECT p.relname::text FROM pg_inherits i JOIN pg_class p ON p.oid = i.inhparent \
                 WHERE i.inhrelid = to_regclass('\"{CALL_ID_CHILD}\"')"
            ))
            .await,
        [[Some("LiteLLM_SpendLogs_litellm_call_id_idx".to_owned())]]
    );
}

#[rstest]
#[tokio::test]
async fn hands_the_migration_lock_to_another_process_between_index_builds() {
    let database = database(&format!(r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS}"#)).await;
    let settings = BuildSettings {
        lock_handover: Duration::from_millis(500),
        ..settings()
    };
    let other_process = async {
        let mut session = database.session().await;
        let held_by_the_build =
            "SELECT count(*)::text FROM pg_locks WHERE locktype = 'advisory' AND granted";
        let try_lock = format!("SELECT pg_try_advisory_lock({LOCK_KEY})::text");
        let mut build_started = false;
        for _ in 0..400 {
            build_started = build_started
                || session.query(held_by_the_build, &[]).await.unwrap() != [[Some("0".to_owned())]];
            if build_started
                && session.query(&try_lock, &[]).await.unwrap() == [[Some("true".to_owned())]]
            {
                return session;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("the migration lock never became free");
    };

    let indexes = spend_log_indexes();
    let (built, _holder) = tokio::join!(
        build_request_log_indexes(&database.connector, "public", &indexes, settings),
        other_process
    );

    assert!(!built);
}

#[rstest]
#[tokio::test]
async fn a_second_run_needs_no_lock_when_every_index_is_in_place() {
    let database = database(&format!(r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS}"#)).await;
    let first = build(&database).await;
    let mut holder = database.session().await;
    holder
        .batch(&format!("SELECT pg_advisory_lock({LOCK_KEY})"))
        .await
        .unwrap();

    let second = build(&database).await;

    assert_eq!((first, second), (true, true));
}

#[rstest]
#[tokio::test]
async fn retries_a_step_whose_lock_frees_up_within_the_attempts() {
    let database = database(PARTITIONED).await;
    let mut writer = database.session().await;
    writer
        .batch(
            r#"BEGIN; INSERT INTO "LiteLLM_SpendLogs" ("request_id", "startTime") VALUES ('open', '2026-08-15')"#,
        )
        .await
        .unwrap();
    let commit = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(600)).await;
        writer.batch("COMMIT").await.unwrap();
    });
    let settings = BuildSettings {
        ddl_lock_attempts: 6,
        ..settings()
    };

    let built = build_request_log_indexes(
        &database.connector,
        "public",
        &spend_log_indexes(),
        settings,
    )
    .await;
    commit.await.unwrap();

    assert!(built);
    assert_eq!(
        valid_indexes(&database).await.len(),
        2 * SPEND_LOG_INDEX_NAMES.len()
    );
}

#[rstest]
#[case::plain(
    r#"CREATE TABLE "LiteLLM_SpendLogs" ("request_id" text NOT NULL, "api_key" text,
    "startTime" timestamp(3) NOT NULL, "litellm_call_id" text, "session_id" text)"#
)]
#[case::partitioned(PARTITIONED)]
#[tokio::test]
async fn leaves_an_index_of_the_managed_name_on_another_table_alone(#[case] spend_logs: &str) {
    let database = database(&format!(
        r#"{spend_logs}; CREATE TABLE elsewhere (session_id text);
        CREATE INDEX "LiteLLM_SpendLogs_session_id_idx" ON elsewhere (session_id)"#
    ))
    .await;

    let built = build(&database).await;

    assert!(!built);
    assert_eq!(
        database
            .rows(
                "SELECT t.relname::text FROM pg_index x JOIN pg_class t ON t.oid = x.indrelid \
                 WHERE x.indexrelid = to_regclass('\"LiteLLM_SpendLogs_session_id_idx\"')"
            )
            .await,
        [[Some("elsewhere".to_owned())]]
    );
    assert_eq!(
        database
            .rows("SELECT count(*)::text FROM pg_class WHERE relname LIKE '%\\_p2026\\_08\\_session\\_id\\_idx'")
            .await,
        [[Some("0".to_owned())]]
    );
}

#[rstest]
#[tokio::test]
async fn builds_every_request_log_index_on_a_fully_migrated_database() {
    let postgres = MigratedPostgres::start().await.unwrap();
    let connector = SqlxConnector::new(postgres.url().parse().unwrap());

    let built = build_all_request_log_indexes(&connector, "public", settings()).await;

    let names: Vec<&str> = REQUEST_LOG_INDEXES.iter().map(|index| index.name).collect();
    let found = connector
        .coordinator()
        .await
        .unwrap()
        .query(
            "SELECT count(*)::text FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid \
             WHERE x.indisvalid AND c.relname = ANY($1::text[])",
            &[Some(&format!("{{{}}}", names.join(",")))],
        )
        .await
        .unwrap();
    assert!(built);
    assert_eq!(found, [[Some(names.len().to_string())]]);
}

#[rstest]
#[tokio::test]
async fn rebuilds_an_index_an_interrupted_build_left_invalid() {
    let database = database(&format!(
        r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS};
        CREATE INDEX "LiteLLM_SpendLogs_session_id_idx" ON "LiteLLM_SpendLogs" ("session_id");
        UPDATE pg_index SET indisvalid = false WHERE indexrelid = '"LiteLLM_SpendLogs_session_id_idx"'::regclass"#
    ))
    .await;

    assert!(build(&database).await);

    assert_eq!(
        valid_indexes(&database).await,
        names(&SPEND_LOG_INDEX_NAMES)
    );
}

#[rstest]
#[tokio::test]
async fn adopts_a_valid_index_of_the_same_definition_under_another_name() {
    let database = database(&format!(
        r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS};
        CREATE INDEX operator_copy ON "LiteLLM_SpendLogs" ("session_id")"#
    ))
    .await;
    let copy = database
        .rows("SELECT 'operator_copy'::regclass::oid::text")
        .await;

    assert!(build(&database).await);

    assert_eq!(
        database
            .rows(r#"SELECT '"LiteLLM_SpendLogs_session_id_idx"'::regclass::oid::text"#)
            .await,
        copy
    );
    assert_eq!(
        database
            .rows("SELECT to_regclass('operator_copy')::text")
            .await,
        [[None]]
    );
}

#[rstest]
#[tokio::test]
async fn refuses_to_build_an_index_a_row_is_too_long_for() {
    let database = database(&format!(
        r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS};
        INSERT INTO "LiteLLM_SpendLogs" ("request_id", "startTime", "session_id")
        SELECT 'long', now(), string_agg(md5(i::text), '') FROM generate_series(1, 200) i"#
    ))
    .await;

    assert!(!build(&database).await);

    assert!(
        !valid_indexes(&database)
            .await
            .contains(&"LiteLLM_SpendLogs_session_id_idx".to_owned())
    );
}

#[rstest]
#[tokio::test]
async fn leaves_the_build_to_the_next_run_while_another_process_holds_the_migration_lock() {
    let database = database(&format!(r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS}"#)).await;
    let mut holder = database.session().await;
    holder
        .batch(&format!("SELECT pg_advisory_lock({LOCK_KEY})"))
        .await
        .unwrap();

    let blocked = build(&database).await;
    holder
        .batch(&format!("SELECT pg_advisory_unlock({LOCK_KEY})"))
        .await
        .unwrap();
    let built = build(&database).await;

    assert_eq!((blocked, built), (false, true));
}

#[rstest]
#[case::interrupted_build("LiteLLM_SpendLogs_session_id_idx", true)]
#[case::reindex_leftover("LiteLLM_SpendLogs_session_id_idx_ccnew", false)]
#[tokio::test]
async fn repairs_invalid_indexes(#[case] name: &str, #[case] kept: bool) {
    let database = database(&format!(
        r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS};
        CREATE INDEX "{name}" ON "LiteLLM_SpendLogs" ("session_id");
        UPDATE pg_index SET indisvalid = false WHERE indexrelid = '"{name}"'::regclass"#
    ))
    .await;

    let repaired =
        repair_invalid_indexes(&database.connector, "public", Duration::from_secs(30)).await;

    assert!(repaired);
    assert_eq!(
        valid_indexes(&database).await.contains(&name.to_owned()),
        kept
    );
    assert_eq!(
        database
            .rows("SELECT count(*)::text FROM pg_index WHERE NOT indisvalid")
            .await,
        [[Some("0".to_owned())]]
    );
}

#[rstest]
#[tokio::test]
async fn leaves_the_repair_while_another_process_holds_the_migration_lock() {
    let database = database(&format!(
        r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS};
        CREATE INDEX "LiteLLM_SpendLogs_session_id_idx" ON "LiteLLM_SpendLogs" ("session_id");
        UPDATE pg_index SET indisvalid = false WHERE indexrelid = '"LiteLLM_SpendLogs_session_id_idx"'::regclass"#
    ))
    .await;
    let mut holder = database.session().await;
    holder
        .batch(&format!("SELECT pg_advisory_lock({LOCK_KEY})"))
        .await
        .unwrap();

    let repaired =
        repair_invalid_indexes(&database.connector, "public", Duration::from_secs(30)).await;

    assert!(!repaired);
}

#[rstest]
#[tokio::test]
async fn sets_replica_identity_full_on_litellm_tables_only() {
    let database = database(&format!(
        r#"CREATE TABLE "LiteLLM_SpendLogs" {SPEND_LOGS}; CREATE TABLE "LiteLLM_TeamTable" (id text);
        CREATE TABLE other (id text)"#
    ))
    .await;

    let applied =
        apply_replica_identity_full(&database.connector, "public", Duration::from_secs(30)).await;

    assert!(applied);
    assert_eq!(
        database
            .rows("SELECT relname::text, relreplident::text FROM pg_class WHERE relkind = 'r' AND relnamespace = 'public'::regnamespace ORDER BY 1")
            .await,
        [
            [Some("LiteLLM_SpendLogs".to_owned()), Some("f".to_owned())],
            [Some("LiteLLM_TeamTable".to_owned()), Some("f".to_owned())],
            [Some("other".to_owned()), Some("d".to_owned())],
        ]
    );
}

/// The index names Prisma derives for a model's `@@index` declarations: `<model>_<columns joined by _>_idx`.
fn prisma_index_names(schema: &str, model: &str) -> Vec<String> {
    let body = schema
        .split(&format!("model {model} {{"))
        .nth(1)
        .and_then(|rest| rest.split("\n}").next())
        .unwrap_or_else(|| panic!("schema.prisma has no model {model}"));
    body.split("@@index([")
        .skip(1)
        .filter_map(|declaration| declaration.split_once("])"))
        .map(|(columns, _)| {
            let joined: Vec<&str> = columns.split(',').map(str::trim).collect();
            format!("{model}_{}_idx", joined.join("_"))
        })
        .collect()
}

#[rstest]
fn every_index_without_a_predicate_is_declared_in_schema_prisma_under_the_same_name() {
    let schema =
        std::fs::read_to_string(format!("{PRISMA_MIGRATIONS_DIR}/../schema.prisma")).unwrap();
    for index in REQUEST_LOG_INDEXES
        .iter()
        .filter(|index| index.predicate().is_none())
    {
        assert!(
            prisma_index_names(&schema, index.table).contains(&index.name.to_owned()),
            "{} is not an @@index of {}",
            index.name,
            index.table
        );
    }
}

#[rstest]
#[case("20250510142544_add_session_id_index_spend_logs")]
#[case("20260228100000_add_spend_logs_composite_index")]
#[case("20260724000000_add_spend_log_tool_index_start_time_idx")]
#[case("20260823000000_add_spend_logs_api_key_starttime_index")]
#[case("20260831120001_spend_logs_litellm_call_id_index")]
fn the_migrations_that_used_to_build_these_indexes_run_no_sql(#[case] name: &str) {
    let sql =
        std::fs::read_to_string(format!("{PRISMA_MIGRATIONS_DIR}/{name}/migration.sql")).unwrap();
    assert!(is_inert_migration(&sql), "{name} runs SQL");
}
