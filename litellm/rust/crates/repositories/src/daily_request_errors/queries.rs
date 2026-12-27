pub(super) async fn request_errors_by_date(
    executor: impl sqlx::PgExecutor<'_>,
    start_date: &str,
    end_date: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_request_errors/queries/request_errors_by_date.sql",
        start_date,
        end_date
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn request_errors_by_entity(
    executor: impl sqlx::PgExecutor<'_>,
    start_date: &str,
    end_date: &str,
    entity_limit: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_request_errors/queries/request_errors_by_entity.sql",
        start_date,
        end_date,
        entity_limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn request_errors_by_status(
    executor: impl sqlx::PgExecutor<'_>,
    start_date: &str,
    end_date: &str,
    entity_limit: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_request_errors/queries/request_errors_by_status.sql",
        start_date,
        end_date,
        entity_limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn add_request_errors(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_request_errors/queries/add_request_errors.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
