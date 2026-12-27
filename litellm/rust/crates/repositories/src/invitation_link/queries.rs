pub(super) async fn records_by_user_id_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/invitation_link/queries/records_by_user_id_by_created_at_desc.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/invitation_link/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}
