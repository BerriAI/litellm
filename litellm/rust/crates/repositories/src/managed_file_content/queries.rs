pub(super) async fn content_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<Vec<u8>>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file_content/queries/content_by_id.sql",
        id_value
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/managed_file_content/queries/delete_by_id.sql",
        id_value
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn insert_record(
    executor: impl sqlx::PgExecutor<'_>,
    content: &[u8],
) -> Result<String, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file_content/queries/insert_record.sql",
        content
    )
    .fetch_one(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use crate::test_support::database_pool;
    use rstest::rstest;
    use sqlx::PgPool;
    use std::error::Error;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn files_preserve_binary_and_empty_content_and_delete_only_the_selected_id(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let content = vec![0, 255, 10, 0, 128];
        let first = super::insert_record(&mut *tx, &content).await?;
        let empty = super::insert_record(&mut *tx, &[]).await?;
        assert_ne!(first, empty);
        assert_eq!(super::content_by_id(&mut *tx, &first).await?, Some(content));
        super::delete_by_id(&mut *tx, &first).await?;
        super::delete_by_id(&mut *tx, &first).await?;
        assert_eq!(super::content_by_id(&mut *tx, &first).await?, None);
        assert_eq!(
            super::content_by_id(&mut *tx, &empty).await?,
            Some(Vec::new())
        );
        Ok(())
    }
}
