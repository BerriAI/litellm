pub(super) async fn association(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
    customer_org_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group_customer_org/queries/association.sql",
        app_group_id,
        customer_org_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_association(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group_customer_org/queries/insert_association.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn change_budget(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
    customer_org_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group_customer_org/queries/change_budget.sql",
        app_group_id,
        customer_org_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn page(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group_customer_org/queries/page.sql",
        app_group_id,
        skip,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_app_group_id_and_customer_org_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
    customer_org_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group_customer_org/queries/record_by_app_group_id_and_customer_org_id.sql",
        app_group_id,
        customer_org_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
    customer_org_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/app_group_customer_org/queries/increment_spend.sql",
        app_group_id,
        customer_org_id,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}
