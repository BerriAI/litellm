pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/tool/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn record_by_tool_name(
    executor: impl sqlx::PgExecutor<'_>,
    tool_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tool/queries/record_by_tool_name.sql", tool_name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_tool_name_in(
    executor: impl sqlx::PgExecutor<'_>,
    tool_name_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tool/queries/records_by_tool_name_in.sql", tool_name_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_discoveries(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/tool/queries/record_discoveries.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn tools_by_input_policy(
    executor: impl sqlx::PgExecutor<'_>,
    policy: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tool/queries/tools_by_input_policy.sql", policy)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn set_policies(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/tool/queries/set_policies.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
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
    async fn tool_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_ToolTable" ("tool_id", "tool_name", "assignments")
                VALUES ($1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "tool_id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(super::records(&mut *tx).await?, "tool_id", &id)?;
        let data: serde_json::Value = serde_json::from_str(
            row["assignments"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        projected_record(
            super::record_by_tool_name(&mut *tx, &key).await?,
            "tool_id",
            &id,
        )?;
        assert!(
            super::record_by_tool_name(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_tool_name_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "tool_id",
            &id,
        )?;
        assert!(
            super::records_by_tool_name_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        Ok(())
    }
}
