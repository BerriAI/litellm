pub(super) async fn record_by_search_tool_id(
    executor: impl sqlx::PgExecutor<'_>,
    search_tool_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/search_tools/queries/record_by_search_tool_id.sql",
        search_tool_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/search_tools/queries/records_by_created_at_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/search_tools/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_record(
    executor: impl sqlx::PgExecutor<'_>,
    search_tool_name: &str,
    litellm_params: &serde_json::value::RawValue,
    search_tool_info: Option<&serde_json::value::RawValue>,
    created_at: chrono::DateTime<chrono::Utc>,
    updated_at: chrono::DateTime<chrono::Utc>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/search_tools/queries/insert_record.sql",
        search_tool_name,
        sqlx::types::Json(litellm_params) as _,
        search_tool_info.map(sqlx::types::Json) as _,
        created_at,
        updated_at
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn delete_by_search_tool_id(
    executor: impl sqlx::PgExecutor<'_>,
    search_tool_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/search_tools/queries/delete_by_search_tool_id.sql",
        search_tool_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_search_tool(
    executor: impl sqlx::PgExecutor<'_>,
    search_tool_id: &str,
    search_tool_name: &str,
    litellm_params: &serde_json::value::RawValue,
    search_tool_info: Option<&serde_json::value::RawValue>,
    updated_at: chrono::DateTime<chrono::Utc>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/search_tools/queries/update_search_tool.sql",
        search_tool_id,
        search_tool_name,
        sqlx::types::Json(litellm_params) as _,
        search_tool_info.map(sqlx::types::Json) as _,
        updated_at
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn replace_stored_params(
    executor: impl sqlx::PgExecutor<'_>,
    search_tool_id: &str,
    expected: &str,
    replacement: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/search_tools/queries/replace_stored_params.sql",
        search_tool_id,
        expected,
        replacement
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
    async fn search_tools_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_SearchToolsTable" (
                        "search_tool_id", "search_tool_name", "litellm_params", "updated_at"
                    )
                VALUES (
                        $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, TIMESTAMP '2026-01-02 10:11:12.345'
                    )
                RETURNING "search_tool_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_search_tool_id(&mut *tx, &key).await?,
            "search_tool_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["litellm_params"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_search_tool_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_created_at_desc(&mut *tx).await?,
            "search_tool_id",
            &id,
        )?;
        projected_record(super::records(&mut *tx).await?, "search_tool_id", &id)?;
        Ok(())
    }
}
