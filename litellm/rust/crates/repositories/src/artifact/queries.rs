pub(super) async fn count_records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/artifact/queries/count_records_by_user_id.sql", user_id)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn delete_by_artifact_id(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact/queries/delete_by_artifact_id.sql",
        artifact_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_artifact_id(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact/queries/record_by_artifact_id.sql",
        artifact_id
    )
    .fetch_optional(executor)
    .await?)
}

#[cfg(test)]
mod record_reads {
    use crate::test_support::{database_pool, seed_record};
    use rstest::rstest;
    use sqlx::PgPool;
    use std::error::Error;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn artifact_reads_return_the_seeded_record(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let before = super::count_records_by_user_id(&mut *tx, &key).await?;
        seed_record(
            &mut tx,
            r#"
                WITH user_row AS (
                    INSERT INTO "LiteLLM_UserTable" ("user_id")
                    VALUES ($1::text)
                    RETURNING "user_id"
                ),
                artifact_row AS (
                    INSERT INTO "LiteLLM_ArtifactTable" ("artifact_id", "user_id", "title")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "artifact_id"
                )
                SELECT "artifact_id"::text FROM artifact_row
            "#,
            &key,
        )
        .await?;
        assert_eq!(
            super::count_records_by_user_id(&mut *tx, &key).await?,
            before + 1
        );
        Ok(())
    }
}
