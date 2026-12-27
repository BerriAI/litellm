pub(super) async fn record_by_attachment_id(
    executor: impl sqlx::PgExecutor<'_>,
    attachment_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy_attachment/queries/record_by_attachment_id.sql",
        attachment_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/policy_attachment/queries/records_by_created_at_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}
