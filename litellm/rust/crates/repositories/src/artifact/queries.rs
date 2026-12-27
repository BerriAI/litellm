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

pub(super) async fn lock_artifact(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/artifact/queries/lock_artifact.sql", artifact_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn artifact_with_shares(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    with_page: bool,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact/queries/artifact_with_shares.sql",
        artifact_id,
        with_page
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn publish_artifact(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
    recipients: Option<&[String]>,
    content: Option<&str>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact/queries/publish_artifact.sql",
        sqlx::types::Json(values) as _,
        recipients,
        content
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn edit_artifact(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    changes: &serde_json::value::RawValue,
    recipients: Option<&[String]>,
    content: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact/queries/edit_artifact.sql",
        artifact_id,
        sqlx::types::Json(changes) as _,
        recipients,
        content
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn visible_artifacts(
    executor: impl sqlx::PgExecutor<'_>,
    filters: &serde_json::value::RawValue,
    rules: &serde_json::value::RawValue,
    offset: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact/queries/visible_artifacts.sql",
        sqlx::types::Json(filters) as _,
        sqlx::types::Json(rules) as _,
        offset,
        take
    )
    .fetch_all(executor)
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
