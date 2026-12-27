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
