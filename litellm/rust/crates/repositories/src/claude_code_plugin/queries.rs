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

pub(super) async fn delete_by_name(
    executor: impl sqlx::PgExecutor<'_>,
    name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/claude_code_plugin/queries/delete_by_name.sql", name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn update_enabled_and_updated_at_by_name(
    executor: impl sqlx::PgExecutor<'_>,
    name: &str,
    enabled: bool,
    updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/update_enabled_and_updated_at_by_name.sql",
        name,
        enabled,
        updated_at
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_rows_manifest_json_and_updated_at_by_id_and_updated_at(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    updated_at: Option<chrono::DateTime<chrono::Utc>>,
    manifest_json: Option<&str>,
    new_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!("src/claude_code_plugin/queries/update_rows_manifest_json_and_updated_at_by_id_and_updated_at.sql", id_value, updated_at, manifest_json, new_updated_at).execute(executor).await?.rows_affected())
}

pub(super) async fn plugin_download_counts(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/plugin_download_counts.sql",
        plugin_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn increment_anonymous_downloads(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/claude_code_plugin/queries/increment_anonymous_downloads.sql",
        plugin_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_publication(
    executor: impl sqlx::PgExecutor<'_>,
    name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/claude_code_plugin/queries/lock_publication.sql", name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn publish_plugin(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/publish_plugin.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn update_publication(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/update_publication.sql",
        record_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn plugin_metadata(
    executor: impl sqlx::PgExecutor<'_>,
    enabled: Option<bool>,
    after: Option<&str>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/plugin_metadata.sql",
        enabled,
        after,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn visible_plugins(
    executor: impl sqlx::PgExecutor<'_>,
    sees_private: bool,
    granted: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/visible_plugins.sql",
        sees_private,
        granted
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
