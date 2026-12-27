pub(super) async fn records_by_stopped_at_null_and_ends_at_gt(
    executor: impl sqlx::PgExecutor<'_>,
    ends_at_gt: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_job/queries/records_by_stopped_at_null_and_ends_at_gt.sql",
        ends_at_gt
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_group_id(
    executor: impl sqlx::PgExecutor<'_>,
    group_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_job/queries/records_by_group_id.sql",
        group_id
    )
    .fetch_all(executor)
    .await?)
}
