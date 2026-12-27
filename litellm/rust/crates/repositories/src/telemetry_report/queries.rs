pub(super) async fn prune_reports(
    executor: impl sqlx::PgExecutor<'_>,
    retention_days: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/telemetry_report/queries/prune_reports.sql",
        retention_days
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn reports_after(
    executor: impl sqlx::PgExecutor<'_>,
    window_end: f64,
    report_id: &str,
    page_size: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/telemetry_report/queries/reports_after.sql",
        window_end,
        report_id,
        page_size
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn save_report(
    executor: impl sqlx::PgExecutor<'_>,
    report_id: &str,
    window_start: f64,
    window_end: f64,
    payload: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/telemetry_report/queries/save_report.sql",
        report_id,
        window_start,
        window_end,
        sqlx::types::Json(payload) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
