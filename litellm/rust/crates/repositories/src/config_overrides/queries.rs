pub(super) async fn record_by_config_type(
    executor: impl sqlx::PgExecutor<'_>,
    config_type: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config_overrides/queries/record_by_config_type.sql",
        config_type
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_config_type_and_config_value(
    executor: impl sqlx::PgExecutor<'_>,
    config_type: &str,
    config_value: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config_overrides/queries/upsert_config_type_and_config_value.sql",
        config_type,
        sqlx::types::Json(config_value) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn delete_by_config_type(
    executor: impl sqlx::PgExecutor<'_>,
    config_type: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config_overrides/queries/delete_by_config_type.sql",
        config_type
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
    async fn config_overrides_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_ConfigOverrides" ("config_type", "config_value", "updated_at")
                VALUES ($1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, TIMESTAMP '2026-01-02 10:11:12.345')
                RETURNING "config_type"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_config_type(&mut *tx, &key).await?,
            "config_type",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["config_value"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_config_type(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
