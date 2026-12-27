pub(super) async fn record_by_access_group_name_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/model_access_group_budget/queries/record_by_access_group_name_with_budget.sql",
        access_group_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/model_access_group_budget/queries/records_with_budget.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_name: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/model_access_group_budget/queries/increment_spend.sql",
        access_group_name,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}
