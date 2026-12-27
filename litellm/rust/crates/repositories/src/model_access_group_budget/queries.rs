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

pub(super) async fn delete_by_access_group_name(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/model_access_group_budget/queries/delete_by_access_group_name.sql",
        access_group_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_budget(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/model_access_group_budget/queries/upsert_budget.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn rows_for_spend_reset(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/model_access_group_budget/queries/rows_for_spend_reset.sql",
        budget_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn reset_linked_spend(
    executor: impl sqlx::PgExecutor<'_>,
    budgets: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/model_access_group_budget/queries/reset_linked_spend.sql",
        sqlx::types::Json(budgets) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_reset_rows(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/model_access_group_budget/queries/lock_reset_rows.sql",
        budget_ids
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}
