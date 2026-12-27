pub(super) async fn record_by_index_name(
    executor: impl sqlx::PgExecutor<'_>,
    index_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store_index/queries/record_by_index_name.sql",
        index_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store_index/queries/records_by_created_at_desc.sql"
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/managed_vector_store_index/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn create_vector_index(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store_index/queries/create_vector_index.sql",
        sqlx::types::Json(values) as _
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
    async fn managed_vector_store_index_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_ManagedVectorStoreIndexTable" ("id", "index_name", "litellm_params", "updated_at")
                VALUES ($1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, TIMESTAMP '2026-01-02 10:11:12.345')
                RETURNING "id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_index_name(&mut *tx, &key).await?,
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
            super::record_by_index_name(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_created_at_desc(&mut *tx).await?,
            "id",
            &id,
        )?;
        projected_record(super::records(&mut *tx).await?, "id", &id)?;
        Ok(())
    }
}
