pub(super) async fn activity_exceptions(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    model_group: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/error_logs/queries/activity_exceptions.sql",
        start,
        end,
        model_group
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn deployment_exceptions(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    model_group: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/error_logs/queries/deployment_exceptions.sql",
        start,
        end,
        model_group
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn model_exception_counts(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    model_group: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/error_logs/queries/model_exception_counts.sql",
        start,
        end,
        model_group
    )
    .fetch_all(executor)
    .await?)
}
