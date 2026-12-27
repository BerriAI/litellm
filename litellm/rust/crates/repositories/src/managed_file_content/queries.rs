pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file_content/queries/record_by_id.sql",
        id_value
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file_content/queries/delete_by_id.sql",
        id_value
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_record(
    executor: impl sqlx::PgExecutor<'_>,
    content: &[u8],
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file_content/queries/insert_record.sql",
        content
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
    async fn managed_file_content_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_ManagedFileContentTable" ("id", "content")
                VALUES ($1::text, decode('f900', 'hex'))
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(super::record_by_id(&mut *tx, &key).await?, "id", &id)?;
        assert_eq!(row["content"], "+QA=");
        assert!(super::record_by_id(&mut *tx, "missing").await?.is_none());
        Ok(())
    }
}
