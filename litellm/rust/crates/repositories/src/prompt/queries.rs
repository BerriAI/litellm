pub(super) async fn records_by_prompt_id_and_environment(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
    environment: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/prompt/queries/records_by_prompt_id_and_environment.sql",
        prompt_id,
        environment
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_prompt_id(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/prompt/queries/records_by_prompt_id.sql", prompt_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/prompt/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn environment_version(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
    environment: &str,
    version: Option<i32>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/prompt/queries/environment_version.sql",
        prompt_id,
        environment,
        version
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn versions_for_environment(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
    environment: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/prompt/queries/versions_for_environment.sql",
        prompt_id,
        environment
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn distinct_environments(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/prompt/queries/distinct_environments.sql", prompt_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_prompt(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/prompt/queries/insert_prompt.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn remove_versions(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
    environment: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/prompt/queries/remove_versions.sql",
        prompt_id,
        environment
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn edit_prompt(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/prompt/queries/edit_prompt.sql",
        record_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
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
    async fn prompt_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_PromptTable" ("id", "prompt_id", "environment", "litellm_params", "updated_at")
                VALUES ($1::text, $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, TIMESTAMP '2026-01-02 10:11:12.345')
                RETURNING "id"::text
            "#, &key).await?;
        let row = projected_record(
            super::records_by_prompt_id_and_environment(&mut *tx, &key, &key).await?,
            "id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["litellm_params"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::records_by_prompt_id_and_environment(&mut *tx, "missing", &key)
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_prompt_id(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_prompt_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(super::records(&mut *tx).await?, "id", &id)?;
        Ok(())
    }
}
