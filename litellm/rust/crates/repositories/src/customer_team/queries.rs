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

pub(super) async fn record_by_customer_team_id_with_budget_and_budget_override(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/record_by_customer_team_id_with_budget_and_budget_override.sql",
        customer_team_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_customer_team_id_in_with_budgets(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/records_by_customer_team_id_in_with_budgets.sql",
        customer_team_id_in
    )
    .fetch_all(executor)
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

pub(super) async fn delete_ids(
    executor: impl sqlx::PgExecutor<'_>,
    ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/customer_team/queries/delete_ids.sql", ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn delete_by_customer_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/delete_by_customer_team_id.sql",
        customer_team_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_parent_org_id_take(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/records_by_parent_org_id_take.sql",
        parent_org_id,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_customer_team_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/records_by_customer_team_id_in.sql",
        customer_team_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn matching_count(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: Option<&str>,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/matching_count.sql",
        parent_org_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn matching_page(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: Option<&str>,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/matching_page.sql",
        parent_org_id,
        skip,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn sort_candidates(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/sort_candidates.sql",
        parent_org_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_team(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/customer_team/queries/lock_team.sql", customer_team_id)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn insert_values(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/insert_values.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_values(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/change_values.sql",
        customer_team_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_default_team(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/insert_default_team.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn affected_by_budget(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/affected_by_budget.sql",
        budget_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_customer_team_id_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/record_by_customer_team_id_with_budget.sql",
        customer_team_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/customer_team/queries/increment_spend.sql",
        customer_team_id,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn reset_window_spend(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/customer_team/queries/reset_window_spend.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn customer_reset_page(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
    now: chrono::DateTime<chrono::Utc>,
    cursor: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/customer_reset_page.sql",
        budget_ids,
        now,
        cursor,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn budget_alert_details(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_team/queries/budget_alert_details.sql",
        customer_team_id
    )
    .fetch_optional(executor)
    .await?)
}
