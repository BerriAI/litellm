pub(super) async fn association(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
    customer_member_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_customer_member/queries/association.sql",
        app_id,
        customer_member_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn save_association(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_customer_member/queries/save_association.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn lock_association(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
    customer_member_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/app_customer_member/queries/lock_association.sql",
        app_id,
        customer_member_id
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}

pub(super) async fn record_by_app_id_and_customer_member_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
    customer_member_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_customer_member/queries/record_by_app_id_and_customer_member_id.sql",
        app_id,
        customer_member_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
    customer_member_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/app_customer_member/queries/increment_spend.sql",
        app_id,
        customer_member_id,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}
