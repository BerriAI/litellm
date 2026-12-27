pub(super) async fn record_by_customer_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/record_by_customer_team_id.sql",
        customer_team_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_records_by_parent_org_id(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/count_records_by_parent_org_id.sql",
        parent_org_id
    )
    .fetch_one(executor)
    .await?)
}
