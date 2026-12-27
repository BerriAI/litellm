pub(super) async fn record_by_toolset_id(
    executor: impl sqlx::PgExecutor<'_>,
    toolset_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_toolset/queries/record_by_toolset_id.sql",
        toolset_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_toolset_name(
    executor: impl sqlx::PgExecutor<'_>,
    toolset_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_toolset/queries/first_record_by_toolset_name.sql",
        toolset_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_toolset_id(
    executor: impl sqlx::PgExecutor<'_>,
    toolset_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_toolset/queries/delete_by_toolset_id.sql",
        toolset_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn lock_toolset(
    executor: impl sqlx::PgExecutor<'_>,
    toolset_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/mcp_toolset/queries/lock_toolset.sql", toolset_id)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn change_toolset(
    executor: impl sqlx::PgExecutor<'_>,
    toolset_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_toolset/queries/change_toolset.sql",
        toolset_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn create_toolset(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_toolset/queries/create_toolset.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn toolsets_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    ids: Option<&[String]>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_toolset/queries/toolsets_by_id.sql", ids)
            .fetch_all(executor)
            .await?,
    )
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
    async fn mcp_toolset_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_MCPToolsetTable" ("toolset_id", "toolset_name", "tools")
                VALUES ($1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "toolset_id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::record_by_toolset_id(&mut *tx, &key).await?,
            "toolset_id",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["tools"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_toolset_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_toolset_name(&mut *tx, &key).await?,
            "toolset_id",
            &id,
        )?;
        assert!(
            super::first_record_by_toolset_name(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
