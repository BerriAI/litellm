pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: i64,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/alert/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_by_detection_key(
    executor: impl sqlx::PgExecutor<'_>,
    detection_key: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/alert/queries/record_by_detection_key.sql",
        detection_key
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn set_alert_status(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: i64,
    status: &str,
    updated_by: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/alert/queries/set_alert_status.sql",
        id_value,
        status,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn alert_history(
    executor: impl sqlx::PgExecutor<'_>,
    requested: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/alert/queries/alert_history.sql",
        sqlx::types::Json(requested) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn latest_alert_id(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/alert/queries/latest_alert_id.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn alert_recipients(
    executor: impl sqlx::PgExecutor<'_>,
    after: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/alert/queries/alert_recipients.sql", after)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn set_open_status(
    executor: impl sqlx::PgExecutor<'_>,
    status: &str,
    actor: &str,
    alert_type: Option<&str>,
    categories: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/alert/queries/set_open_status.sql",
        status,
        actor,
        alert_type,
        categories
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn alert_summaries(
    executor: impl sqlx::PgExecutor<'_>,
    after: i64,
    through: i64,
    categories: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/alert/queries/alert_summaries.sql",
        after,
        through,
        categories
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_detections(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
    remaining: Option<i64>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/alert/queries/record_detections.sql",
        sqlx::types::Json(rows) as _,
        remaining
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn alert_page(
    executor: impl sqlx::PgExecutor<'_>,
    status: &str,
    before: Option<i64>,
    categories: Option<&[String]>,
    limit: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/alert/queries/alert_page.sql",
        status,
        before,
        categories,
        limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn create_alert(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/alert/queries/create_alert.sql",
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
    async fn alert_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_Alert" (
                        "detection_key", "type", "resource_type", "resource_id",
                        "window_start", "window_end", "evidence"
                    )
                VALUES (
                        $1::text, 'budget', 'user', $1::text,
                        TIMESTAMP '2026-01-02 10:11:12.345', TIMESTAMP '2026-01-03 10:11:12.345', '{"text":"A, 한","values":[null,2]}'::jsonb
                    )
                RETURNING "id"::text
            "#, &key).await?;
        let row = projected_record(super::record_by_id(&mut *tx, id.parse()?).await?, "id", &id)?;
        let data: serde_json::Value =
            serde_json::from_str(row["evidence"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        projected_record(
            super::record_by_detection_key(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::record_by_detection_key(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
