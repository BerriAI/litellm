pub(super) async fn record_by_app_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app/queries/record_by_app_id.sql", app_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn change_values(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app/queries/change_values.sql",
        app_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_binding(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app/queries/insert_binding.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_app_group_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app/queries/records_by_app_group_id.sql", app_group_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn bound_count(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/app/queries/bound_count.sql")
        .fetch_one(executor)
        .await?)
}

pub(super) async fn binding(
    executor: impl sqlx::PgExecutor<'_>,
    resource_type: &str,
    resource_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app/queries/binding.sql", resource_type, resource_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn bindings(
    executor: impl sqlx::PgExecutor<'_>,
    resource_type: &str,
    resource_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app/queries/bindings.sql", resource_type, resource_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn visible_page(
    executor: impl sqlx::PgExecutor<'_>,
    resource_type: &str,
    app_ids: Option<&[String]>,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app/queries/visible_page.sql",
        resource_type,
        app_ids,
        skip,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/app/queries/increment_spend.sql", app_id, cost)
            .execute(executor)
            .await?
            .rows_affected(),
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
    async fn app_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_AppTable" ("app_id", "alias", "created_by", "updated_by")
                VALUES ($1::text, $1::text, $1::text, $1::text)
                RETURNING "app_id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(
            super::record_by_app_id(&mut *tx, &key).await?,
            "app_id",
            &id,
        )?;
        assert!(
            super::record_by_app_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
