pub(super) async fn count_records_by_plugin_id(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_download/queries/count_records_by_plugin_id.sql",
        plugin_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn download_history(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_id: &str,
    before: Option<i64>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_download/queries/download_history.sql",
        plugin_id,
        before,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_download(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/claude_code_plugin_download/queries/record_download.sql",
        sqlx::types::Json(values) as _
    )
    .execute(executor)
    .await?;
    Ok(())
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
    async fn claude_code_plugin_download_reads_return_the_seeded_record(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let before = super::count_records_by_plugin_id(&mut *tx, &key).await?;
        seed_record(&mut tx, r#"
                WITH claude_code_plugin_row AS (
                    INSERT INTO "LiteLLM_ClaudeCodePluginTable" ("id", "name")
                    VALUES ($1::text, $1::text)
                    RETURNING "id"
                ),
                claude_code_plugin_download_row AS (
                    INSERT INTO "LiteLLM_ClaudeCodePluginDownload" ("plugin_id", "digest", "authenticated")
                    VALUES ($1::text, $1::text, true)
                    RETURNING "id"
                )
                SELECT "id"::text FROM claude_code_plugin_download_row
            "#, &key).await?;
        assert_eq!(
            super::count_records_by_plugin_id(&mut *tx, &key).await?,
            before + 1
        );
        Ok(())
    }
}
