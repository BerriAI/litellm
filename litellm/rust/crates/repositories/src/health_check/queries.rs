pub(super) async fn health_history(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: Option<&str>,
    status: Option<&str>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/health_check/queries/health_history.sql",
        model_name,
        status,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_health_check(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/health_check/queries/record_health_check.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn latest_for_models(
    executor: impl sqlx::PgExecutor<'_>,
    names: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/health_check/queries/latest_for_models.sql", names)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn latest_checks(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/health_check/queries/latest_checks.sql")
            .fetch_all(executor)
            .await?,
    )
}
