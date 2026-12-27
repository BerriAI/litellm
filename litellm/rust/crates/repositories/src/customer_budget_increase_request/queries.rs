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

pub(super) async fn submit(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_budget_increase_request/queries/submit.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn matching_count(
    executor: impl sqlx::PgExecutor<'_>,
    status: Option<&str>,
    customer_member_id: Option<&str>,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_budget_increase_request/queries/matching_count.sql",
        status,
        customer_member_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn matching_page(
    executor: impl sqlx::PgExecutor<'_>,
    status: Option<&str>,
    customer_member_id: Option<&str>,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_budget_increase_request/queries/matching_page.sql",
        status,
        customer_member_id,
        skip,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn claim_review(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
    status: &str,
    reviewed_by: &str,
    reviewed_at: chrono::DateTime<chrono::Utc>,
    notes: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/customer_budget_increase_request/queries/claim_review.sql",
        request_id,
        status,
        reviewed_by,
        reviewed_at,
        notes
    )
    .execute(executor)
    .await?
    .rows_affected())
}
