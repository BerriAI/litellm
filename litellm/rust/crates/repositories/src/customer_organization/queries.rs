pub(super) async fn record_by_customer_org_id_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/record_by_customer_org_id_with_budget.sql",
        customer_org_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_records_by_budget_template_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    budget_template_ids_has: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/count_records_by_budget_template_ids_has.sql",
        budget_template_ids_has
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn records_by_budget_id(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/records_by_budget_id.sql",
        budget_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_alias_take(
    executor: impl sqlx::PgExecutor<'_>,
    alias: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/records_by_alias_take.sql",
        alias,
        take
    )
    .fetch_all(executor)
    .await?)
}
