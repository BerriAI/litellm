pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user_notifications/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_request_if_new(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_notifications/queries/insert_request_if_new.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_request_id(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_notifications/queries/record_by_request_id.sql",
        request_id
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
    async fn user_notifications_reads_return_the_seeded_record(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_UserNotifications" ("request_id", "user_id", "justification", "status")
                VALUES ($1::text, $1::text, $1::text, $1::text)
                RETURNING "request_id"::text
            "#, &key).await?;
        projected_record(super::records(&mut *tx).await?, "request_id", &id)?;
        Ok(())
    }
}
