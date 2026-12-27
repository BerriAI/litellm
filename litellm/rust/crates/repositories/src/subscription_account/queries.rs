pub(super) async fn records_by_created_at_asc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/subscription_account/queries/records_by_created_at_asc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_subscription_account_id(
    executor: impl sqlx::PgExecutor<'_>,
    subscription_account_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/subscription_account/queries/record_by_subscription_account_id.sql",
        subscription_account_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_account(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/subscription_account/queries/insert_account.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_fee(
    executor: impl sqlx::PgExecutor<'_>,
    subscription_account_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/subscription_account/queries/change_fee.sql",
        subscription_account_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn remove_account(
    executor: impl sqlx::PgExecutor<'_>,
    subscription_account_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/subscription_account/queries/remove_account.sql",
        subscription_account_id
    )
    .fetch_optional(executor)
    .await?)
}
