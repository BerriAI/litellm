pub(super) async fn record_by_name(
    executor: impl sqlx::PgExecutor<'_>,
    name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/claude_code_plugin/queries/record_by_name.sql", name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_enabled(
    executor: impl sqlx::PgExecutor<'_>,
    enabled: bool,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/records_by_enabled.sql",
        enabled
    )
    .fetch_all(executor)
    .await?)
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
    async fn claude_code_plugin_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_ClaudeCodePluginTable" ("id", "name", "enabled")
                VALUES ($1::text, $1::text, true)
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(super::record_by_name(&mut *tx, &key).await?, "id", &id)?;
        assert!(super::record_by_name(&mut *tx, "missing").await?.is_none());
        projected_record(super::records_by_enabled(&mut *tx, true).await?, "id", &id)?;
        Ok(())
    }
}
