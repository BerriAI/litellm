pub(super) async fn records_by_vector_store_id_in_take(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id_in: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/records_by_vector_store_id_in_take.sql",
        vector_store_id_in,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_vector_store_id(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/record_by_vector_store_id.sql",
        vector_store_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_vector_store_name_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/records_by_vector_store_name_by_created_at_desc.sql",
        vector_store_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!(
            "src/managed_vector_stores/queries/records_by_created_at_desc.sql"
        )
        .fetch_all(executor)
        .await?,
    )
}

pub(super) async fn records_by_vector_store_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/records_by_vector_store_id_in.sql",
        vector_store_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn update_vector_store_metadata_by_vector_store_id(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id: &str,
    vector_store_metadata: Option<&serde_json::value::RawValue>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/update_vector_store_metadata_by_vector_store_id.sql",
        vector_store_id,
        vector_store_metadata.map(sqlx::types::Json) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_vector_store_id(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/delete_by_vector_store_id.sql",
        vector_store_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_vector_store(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/insert_vector_store.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_vector_store(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/change_vector_store.sql",
        vector_store_id,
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
    async fn managed_vector_stores_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_ManagedVectorStoresTable" (
                        "vector_store_id", "custom_llm_provider", "vector_store_name", "vector_store_metadata",
                        "updated_at"
                    )
                VALUES (
                        $1::text, $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb,
                        TIMESTAMP '2026-01-02 10:11:12.345'
                    )
                RETURNING "vector_store_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::records_by_vector_store_id_in_take(&mut *tx, std::slice::from_ref(&key), 100000)
                .await?,
            "vector_store_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["vector_store_metadata"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::records_by_vector_store_id_in_take(&mut *tx, &[], 100000)
                .await?
                .is_empty()
        );
        projected_record(
            super::record_by_vector_store_id(&mut *tx, &key).await?,
            "vector_store_id",
            &id,
        )?;
        assert!(
            super::record_by_vector_store_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_vector_store_name_by_created_at_desc(&mut *tx, &key).await?,
            "vector_store_id",
            &id,
        )?;
        assert!(
            super::records_by_vector_store_name_by_created_at_desc(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_created_at_desc(&mut *tx).await?,
            "vector_store_id",
            &id,
        )?;
        projected_record(
            super::records_by_vector_store_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "vector_store_id",
            &id,
        )?;
        Ok(())
    }
}
