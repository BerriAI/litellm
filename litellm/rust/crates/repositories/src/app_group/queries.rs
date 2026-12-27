pub(super) async fn record_by_app_group_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group/queries/record_by_app_group_id.sql",
        app_group_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_values(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group/queries/insert_values.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_values(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group/queries/change_values.sql",
        app_group_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_name(
    executor: impl sqlx::PgExecutor<'_>,
    name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app_group/queries/record_by_name.sql", name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn page(
    executor: impl sqlx::PgExecutor<'_>,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app_group/queries/page.sql", skip, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/app_group/queries/increment_spend.sql",
        app_group_id,
        cost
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
    async fn app_group_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_AppGroupTable" ("app_group_id", "name", "metadata", "created_by", "updated_by")
                VALUES ($1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, $1::text, $1::text)
                RETURNING "app_group_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_app_group_id(&mut *tx, &key).await?,
            "app_group_id",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["metadata"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_app_group_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
