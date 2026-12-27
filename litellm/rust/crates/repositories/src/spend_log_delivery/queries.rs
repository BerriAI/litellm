pub(super) async fn has_delivery(
    executor: impl sqlx::PgExecutor<'_>,
    delivery_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_delivery/queries/has_delivery.sql",
        delivery_id
    )
    .fetch_all(executor)
    .await?)
}
