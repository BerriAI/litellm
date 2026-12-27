pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/sso_config/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn update_sso_settings_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    sso_settings: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/sso_config/queries/update_sso_settings_by_id.sql",
        id_value,
        sqlx::types::Json(sso_settings) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_id_and_sso_settings_with_replacement(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    sso_settings: &serde_json::value::RawValue,
    new_sso_settings: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/sso_config/queries/upsert_id_and_sso_settings_with_replacement.sql",
        id_value,
        sqlx::types::Json(sso_settings) as _,
        sqlx::types::Json(new_sso_settings) as _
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
    async fn sso_config_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_SSOConfig" ("id", "sso_settings", "updated_at")
                VALUES ($1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, TIMESTAMP '2026-01-02 10:11:12.345')
                RETURNING "id"::text
            "#, &key).await?;
        let row = projected_record(super::record_by_id(&mut *tx, &key).await?, "id", &id)?;
        let data: serde_json::Value = serde_json::from_str(
            row["sso_settings"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(super::record_by_id(&mut *tx, "missing").await?.is_none());
        Ok(())
    }
}
