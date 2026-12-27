pub(super) async fn scan_result(
    executor: impl sqlx::PgExecutor<'_>,
    submission_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/scan_result.sql",
        submission_id
    )
    .fetch_all(executor)
    .await?)
}
