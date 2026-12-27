pub(super) async fn record_by_request_id(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_budget_increase_request/queries/record_by_request_id.sql",
        request_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_records_by_customer_member_id_and_status(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
    status: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/customer_budget_increase_request/queries/count_records_by_customer_member_id_and_status.sql", customer_member_id, status).fetch_one(executor).await?)
}
