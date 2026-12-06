//! `litellm-server db init`: the schema installed into an empty database by the binary.

use litellm_infra_postgres::schema::verify_schema;
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::server::{free_port, run};
use serial_test::serial;

use super::{Fixture, STARTUP, set};

/// Spawns `db init` with the fixture's own configuration and returns its exit code.
async fn init_code(fx: &Fixture, case: &str) -> (Option<i32>, String) {
    let mut server = fx.spawn(case, &fx.config(), &["db", "init"]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    (status.code(), server.output_text())
}

fn empty_fixture(case: &str) -> Fixture {
    Fixture::with_db(case, TestDb::empty(case).unwrap())
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn cli_exits_0_on_empty_and_on_repeat_2_on_foreign_4_on_unreachable() {
    let fx = empty_fixture("db_init_codes");
    let (code, output) = init_code(&fx, "db_init_codes_first").await;
    assert_eq!(code, Some(0), "{output}");
    assert!(output.contains("schema created"), "{output}");
    let pool = fx.db.pool().await.unwrap();
    verify_schema(&pool).await.unwrap();
    pool.close().await;

    let (code, output) = init_code(&fx, "db_init_codes_repeat").await;
    assert_eq!(code, Some(0), "{output}");
    assert!(output.contains("schema already initialized"), "{output}");

    let foreign = empty_fixture("db_init_foreign");
    let pool = foreign.db.pool().await.unwrap();
    sqlx::query!("CREATE TABLE foreign_thing (id integer)")
        .execute(&pool)
        .await
        .unwrap();
    pool.close().await;
    let (code, output) = init_code(&foreign, "db_init_foreign_run").await;
    assert_eq!(code, Some(2), "{output}");
    assert!(output.contains("database_not_empty"), "{output}");
    assert!(output.contains("section 9"), "{output}");

    let port = free_port().unwrap();
    let pg_url = format!("postgres://litellm_rust@127.0.0.1:{port}/nowhere");
    let unreachable = toml::Value::String(fx.secret_file("pg_url_unreachable", &pg_url));
    let mut config = fx.config();
    set(&mut config, "postgres.url", unreachable.clone());
    set(&mut config, "postgres.listen_url", unreachable);
    let mut server = fx.spawn("db_init_unreachable", &config, &["db", "init"]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(4), "{}", server.output_text());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn config_flag_is_accepted_after_the_subcommand() {
    let fx = empty_fixture("db_init_flag");
    let mut first = fx.spawn("db_init_flag_before", &fx.config(), &["db", "init"]);
    let status = first.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(0), "{}", first.output_text());

    let path = first.config_path().to_str().unwrap().to_owned();
    let after = run(&["db", "init", "--config", &path], &[]).unwrap();
    assert_eq!(after.status.code(), Some(0), "{after:?}");
    assert!(
        String::from_utf8_lossy(&after.stdout).contains("schema already initialized"),
        "{after:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn needs_the_full_config_and_its_resolvable_secrets() {
    let fx = empty_fixture("db_init_full_config");
    // A secret reference whose file does not exist: the same resolution as startup (exit 4).
    let mut unresolved = fx.config();
    set(
        &mut unresolved,
        "postgres.url",
        toml::Value::String(fx.secret_ref("absent")),
    );
    let mut server = fx.spawn("db_init_no_secret", &unresolved, &["db", "init"]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(4), "{}", server.output_text());

    // A key anywhere in the file that startup rejects is rejected here too (exit 2), which a
    // reader of `postgres.url` alone would not notice.
    let mut config = fx.config();
    set(&mut config, "no_such_table.key", toml::Value::Integer(1));
    let (code, output) = {
        let mut server = fx.spawn("db_init_bad_key", &config, &["db", "init"]);
        let status = server.wait_exit(STARTUP).await.unwrap();
        (status.code(), server.output_text())
    };
    assert_eq!(code, Some(2), "{output}");

    // Nothing was installed by either run.
    let pool = fx.db.pool().await.unwrap();
    assert!(verify_schema(&pool).await.is_err());
    pool.close().await;
}
