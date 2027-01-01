//! Competing repository writes with independently committed PostgreSQL state.

mod support;

use litellm_db_testing::{DatabasePair, FirstWrite, run_contended};
use litellm_repositories::{
    Database, Inserted, JwtKeyMappingRepository, NewKeyMapping, NewUserDefaults, SignIn,
    UserRepository,
};
use rstest::rstest;
use sqlx::{Executor, Row};

use support::with_replica;

#[rstest]
#[case::committed(FirstWrite::Commit, Inserted::Conflict(Some("first".to_owned())), "first")]
#[case::rolled_back(FirstWrite::Rollback, Inserted::Created("second".to_owned()), "second")]
#[tokio::test(flavor = "multi_thread")]
async fn competing_registrations_return_the_mapping_that_commits(
    #[future(awt)] with_replica: (DatabasePair, Database),
    #[case] finish: FirstWrite,
    #[case] expected: Inserted<String>,
    #[case] stored: &str,
) {
    let (pair, database) = with_replica;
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
    #[future(awt)] with_replica: (DatabasePair, Database),
    #[case] finish: FirstWrite,
    #[case] role: &str,
) {
    let (pair, database) = with_replica;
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
