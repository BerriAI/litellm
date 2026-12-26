use std::path::Path;

use litellm_db_testing::{MigratedPostgres, PRISMA_MIGRATIONS_DIR, prisma_migrations};
use rstest::rstest;

#[rstest]
#[tokio::test]
async fn real_prisma_migrations_apply_to_a_fresh_postgres() {
    let postgres = MigratedPostgres::start().await.unwrap();

    #[expect(
        clippy::disallowed_methods,
        reason = "the test schema has no offline query data"
    )]
    let applied: i64 = sqlx::query_scalar("SELECT count(*) FROM _sqlx_migrations WHERE success")
        .fetch_one(postgres.pool())
        .await
        .unwrap();

    let expected = prisma_migrations(Path::new(PRISMA_MIGRATIONS_DIR))
        .unwrap()
        .len();
    assert_eq!(applied as usize, expected);
}

#[rstest]
#[tokio::test]
async fn an_unrelated_write_does_not_release_the_first_transaction_as_a_winner() {
    use litellm_db_testing::{Error, FirstWrite, run_contended};
    use sqlx::{Executor, Row};

    let postgres = MigratedPostgres::start().await.unwrap();
    let mut first = postgres.pool().begin().await.unwrap();
    first
        .execute(r#"INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('first')"#)
        .await
        .unwrap();
    let other = postgres
        .pool()
        .execute(r#"INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('unrelated')"#);

    let result = run_contended(first, FirstWrite::Commit, other).await;

    assert!(matches!(result, Err(Error::NoContention)));
    let rows = postgres
        .pool()
        .fetch_all(
            r#"SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id IN ('first', 'unrelated')"#,
        )
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get::<String, _>(0), "unrelated");
}
