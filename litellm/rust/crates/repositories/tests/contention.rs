//! Competing repository writes with independently committed PostgreSQL state.

mod support;

use litellm_db_testing::{DatabasePair, FirstWrite, MigratedPostgres, run_contended};
use litellm_repositories::{
    Inserted, JwtKeyMappingRepository, NewKeyMapping, NewUserDefaults, SignIn, UserRepository,
};
use rstest::{fixture, rstest};
use sqlx::{Executor, Row};

#[fixture]
async fn pair() -> DatabasePair {
    DatabasePair::start().await.unwrap()
}

#[rstest]
#[case::committed(FirstWrite::Commit, Inserted::Conflict(Some("first".to_owned())), "first")]
#[case::rolled_back(FirstWrite::Rollback, Inserted::Created("second".to_owned()), "second")]
#[tokio::test(flavor = "multi_thread")]
async fn competing_registrations_return_the_mapping_that_commits(
    #[future(awt)] pair: DatabasePair,
    #[case] finish: FirstWrite,
    #[case] expected: Inserted<String>,
    #[case] stored: &str,
) {
    let database = support::database(pair.writer.url(), Some(pair.reader.url()), 2, None).await;
    let mappings = JwtKeyMappingRepository::new(database);
    let writer = pair.writer.pool();
    writer
        .execute(r#"INSERT INTO "LiteLLM_VerificationToken" (token) VALUES ('first'), ('second')"#)
        .await
        .unwrap();
    let mut first = writer.begin().await.unwrap();
    first
        .execute(
            r#"
            INSERT INTO "LiteLLM_JWTKeyMapping" (id, jwt_issuer, jwt_claim_name, jwt_claim_value, token)
            VALUES ('mapping', '', 'sub', 'alice', 'first')
            "#,
        )
        .await
        .unwrap();

    let insert = mappings.insert(NewKeyMapping {
        jwt_claim_name: "sub",
        jwt_claim_value: "alice",
        jwt_issuer: None,
        token: "second",
        written_by: "test",
    });
    let outcome = run_contended(first, finish, insert).await.unwrap();

    assert_eq!(outcome.unwrap(), expected);
    let mapping = writer
        .fetch_one(r#"SELECT token FROM "LiteLLM_JWTKeyMapping" WHERE jwt_claim_value = 'alice'"#)
        .await
        .unwrap();
    assert_eq!(mapping.get::<String, _>(0), stored);
}

#[rstest]
#[case::committed(FirstWrite::Commit, "internal_user")]
#[case::rolled_back(FirstWrite::Rollback, "internal_user_view_only")]
#[tokio::test]
async fn competing_sign_ins_return_the_committed_user_even_when_the_reader_is_empty(
    #[future(awt)] pair: DatabasePair,
    #[case] finish: FirstWrite,
    #[case] role: &str,
) {
    let database = support::database(pair.writer.url(), Some(pair.reader.url()), 2, None).await;
    let users = UserRepository::new(database);
    let writer = pair.writer.pool();
    let mut first = writer.begin().await.unwrap();
    first.execute(
        r#"INSERT INTO "LiteLLM_UserTable" (user_id, user_role) VALUES ('shared', 'internal_user')"#
    ).await.unwrap();

    let sign_in = SignIn::by_id("shared");
    let defaults = NewUserDefaults {
        user_role: Some("internal_user_view_only".into()),
        ..Default::default()
    };
    let inserted = run_contended(first, finish, users.insert(&sign_in, &defaults))
        .await
        .unwrap()
        .unwrap();

    let user = match (finish, inserted) {
        (FirstWrite::Commit, Inserted::Conflict(Some(user)))
        | (FirstWrite::Rollback, Inserted::Created(user)) => user,
        _ => panic!("the insert must report a conflict only when the first sign-in committed"),
    };
    let stored = writer
        .fetch_one(r#"SELECT user_role FROM "LiteLLM_UserTable" WHERE user_id = 'shared'"#)
        .await
        .unwrap();
    assert_eq!(user.user_id, sign_in.user_id);
    assert_eq!(stored.get::<String, _>(0), role);
    assert_eq!(user.user_role.as_deref(), Some(role));
}

#[fixture]
async fn missing_email() -> MigratedPostgres {
    let postgres = MigratedPostgres::start().await.unwrap();
    support::configure_schema(
        &postgres,
        r#"INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('shared')"#,
    )
    .await;
    postgres
}

async fn competing_backfill(
    postgres: &MigratedPostgres,
    finish: FirstWrite,
    candidate: &str,
) -> (Option<String>, String) {
    let users = UserRepository::new(support::database(postgres.url(), None, 2, None).await);
    let mut first = postgres.pool().begin().await.unwrap();
    first.execute(
        r#"UPDATE "LiteLLM_UserTable" SET user_email = 'first@example.com' WHERE user_id = 'shared'"#
    ).await.unwrap();
    let returned = run_contended(
        first,
        finish,
        users.backfill_email("shared", candidate, false),
    )
    .await
    .unwrap()
    .unwrap();
    let stored = postgres
        .pool()
        .fetch_one(r#"SELECT user_email FROM "LiteLLM_UserTable" WHERE user_id = 'shared'"#)
        .await
        .unwrap();
    (returned, stored.get(0))
}

#[rstest]
#[case::same_email("first@example.com")]
#[case::different_email("second@example.com")]
#[tokio::test]
async fn a_later_email_backfill_returns_the_already_committed_email(
    #[future(awt)] missing_email: MigratedPostgres,
    #[case] candidate: &str,
) {
    let users = UserRepository::new(support::database(missing_email.url(), None, 2, None).await);
    let first = users
        .backfill_email("shared", "first@example.com", false)
        .await
        .unwrap();
    let later = users
        .backfill_email("shared", candidate, false)
        .await
        .unwrap();

    assert_eq!(first.as_deref(), Some("first@example.com"));
    assert_eq!(later, first);
}

#[rstest]
#[case::same_email("first@example.com")]
#[case::different_email("second@example.com")]
#[tokio::test]
async fn a_losing_email_backfill_preserves_the_committed_email(
    #[future(awt)] missing_email: MigratedPostgres,
    #[case] candidate: &str,
) {
    let (_, stored) = competing_backfill(&missing_email, FirstWrite::Commit, candidate).await;
    assert_eq!(stored, "first@example.com");
}

#[rstest]
#[tokio::test]
async fn email_backfill_returns_its_own_write_after_a_rollback(
    #[future(awt)] missing_email: MigratedPostgres,
) {
    let (returned, stored) =
        competing_backfill(&missing_email, FirstWrite::Rollback, "second@example.com").await;
    assert_eq!(stored, "second@example.com");
    assert_eq!(returned, Some(stored));
}

#[rstest]
#[case::same_email("first@example.com")]
#[case::different_email("second@example.com")]
#[ignore = "Known missing result on the Python host, run separately in the Rust DB workflow"]
#[tokio::test]
async fn email_backfill_returns_the_concurrent_winner(
    #[future(awt)] missing_email: MigratedPostgres,
    #[case] candidate: &str,
) {
    let (returned, stored) =
        competing_backfill(&missing_email, FirstWrite::Commit, candidate).await;
    assert_eq!(stored, "first@example.com");
    assert_eq!(returned, Some(stored));
}
