//! Repository calls that need separate sessions, committed state, or a lagging reader.

mod support;

use litellm_db_testing::{DatabasePair, MigratedPostgres, PoolMode, Pooler, wait_until_blocking};
use litellm_repositories::{
    Inserted, JwtKeyMappingRepository, NewKeyMapping, Side, SignIn, UserRepository,
};
use rstest::{fixture, rstest};
use sqlx::{Executor, Row};

#[fixture]
async fn pair() -> DatabasePair {
    DatabasePair::start().await.unwrap()
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_pooled_writer_read_sees_the_new_role_while_the_reader_is_behind(
    #[future(awt)] pair: DatabasePair,
) {
    let (writer, reader) = tokio::try_join!(
        Pooler::pgbouncer(PoolMode::Transaction, &pair.writer, 1),
        Pooler::pgbouncer(PoolMode::Transaction, &pair.reader, 1)
    )
    .unwrap();
    let writer_url = format!("{}?pgbouncer=true", writer.url());
    let reader_url = format!("{}?pgbouncer=true", reader.url());
    let users =
        UserRepository::new(support::database(&writer_url, Some(&reader_url), 2, None).await);
    let seed = async |postgres: &MigratedPostgres, role: &str| {
        #[expect(
            clippy::disallowed_methods,
            reason = "Seed independent roles on each database"
        )]
        sqlx::query(
            r#"INSERT INTO "LiteLLM_UserTable" (user_id, user_role) VALUES ('shared', $1)"#,
        )
        .bind(role)
        .execute(postgres.pool())
        .await
        .unwrap();
    };
    seed(&pair.writer, "internal_user").await;
    seed(&pair.reader, "internal_user_view_only").await;
    let read = async |side| {
        users
            .resolve(&SignIn::by_id("shared"), side)
            .await
            .unwrap()
            .unwrap()
            .user_role
    };

    assert_eq!(read(Side::Writer).await.as_deref(), Some("internal_user"));
    let stored = users
        .set_role("shared", "proxy_admin")
        .await
        .unwrap()
        .unwrap();

    assert_eq!(stored.user_role.as_deref(), Some("proxy_admin"));
    assert_eq!(
        read(Side::Read).await.as_deref(),
        Some("internal_user_view_only")
    );
    assert_eq!(read(Side::Writer).await.as_deref(), Some("proxy_admin"));
}

#[rstest]
#[case::implicit_public("", "proxy_admin", "internal_user_view_only")]
#[case::explicit_public("?schema=public", "proxy_admin", "internal_user_view_only")]
#[case::custom_schema("?schema=Other%20Schema", "internal_user", "proxy_admin")]
#[tokio::test(flavor = "multi_thread")]
async fn a_role_change_only_updates_the_model_schema(
    #[case] query: &str,
    #[case] public_role: &str,
    #[case] other_role: &str,
) {
    let postgres = MigratedPostgres::start_with_shadow_schema().await.unwrap();
    support::configure_schema(&postgres, r#"
        CREATE TABLE "Other Schema"."LiteLLM_UserTable" (LIKE public."LiteLLM_UserTable" INCLUDING ALL);
        CREATE TABLE "Other Schema"."LiteLLM_OrganizationMembership" (LIKE public."LiteLLM_OrganizationMembership" INCLUDING ALL);
        INSERT INTO public."LiteLLM_UserTable" (user_id, user_role) VALUES ('shared', 'internal_user');
        INSERT INTO "Other Schema"."LiteLLM_UserTable" (user_id, user_role) VALUES ('shared', 'internal_user_view_only');
    "#).await;
    let url = format!("{}{query}", postgres.url());
    let users = UserRepository::new(support::database(&url, None, 2, None).await);

    users
        .set_role("shared", "proxy_admin")
        .await
        .unwrap()
        .unwrap();

    let roles = postgres
        .pool()
        .fetch_one(
            r#"
            SELECT current_schema()::text,
                (SELECT user_role FROM public."LiteLLM_UserTable" WHERE user_id = 'shared'),
                (SELECT user_role FROM "Other Schema"."LiteLLM_UserTable" WHERE user_id = 'shared')
            "#,
        )
        .await
        .unwrap();
    assert_eq!(roles.get::<String, _>(0), "Other Schema");
    assert_eq!(roles.get::<String, _>(1), public_role);
    assert_eq!(roles.get::<String, _>(2), other_role);
}

#[rstest]
#[case::committed(true, Inserted::Conflict(Some("first".to_owned())), "first")]
#[case::rolled_back(false, Inserted::Created("second".to_owned()), "second")]
#[tokio::test(flavor = "multi_thread")]
async fn competing_registrations_return_the_mapping_that_commits(
    #[future(awt)] pair: DatabasePair,
    #[case] commit: bool,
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
    let release = async {
        wait_until_blocking(&mut first).await.unwrap();
        if commit {
            first.commit().await.unwrap();
        } else {
            first.rollback().await.unwrap();
        }
    };
    let (outcome, ()) = tokio::join!(insert, release);

    assert_eq!(outcome.unwrap(), expected);
    let mapping = writer
        .fetch_one(r#"SELECT token FROM "LiteLLM_JWTKeyMapping" WHERE jwt_claim_value = 'alice'"#)
        .await
        .unwrap();
    assert_eq!(mapping.get::<String, _>(0), stored);
}
