pub(super) async fn record_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deprecated_verification_token/queries/record_by_token.sql",
        token
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_rows_by_revoke_at_lt(
    executor: impl sqlx::PgExecutor<'_>,
    revoke_at_lt: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/deprecated_verification_token/queries/delete_rows_by_revoke_at_lt.sql",
        revoke_at_lt
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn save_grace_period(
    executor: impl sqlx::PgExecutor<'_>,
    old_token: &str,
    new_token: &str,
    revoke_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/deprecated_verification_token/queries/save_grace_period.sql",
        old_token,
        new_token,
        revoke_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

#[cfg(test)]
mod record_reads {
    use crate::test_support::{database_pool, projected_record, seed_record};
    use rstest::rstest;
    use sqlx::PgPool;
    use std::error::Error;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn deprecated_verification_token_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_DeprecatedVerificationToken" ("id", "token", "active_token_id", "revoke_at")
                VALUES ($1::text, $1::text, $1::text, TIMESTAMP '2026-01-02 10:11:12.345')
                RETURNING "id"::text
            "#, &key).await?;
        projected_record(super::record_by_token(&mut *tx, &key).await?, "id", &id)?;
        assert!(super::record_by_token(&mut *tx, "missing").await?.is_none());
        Ok(())
    }
}
