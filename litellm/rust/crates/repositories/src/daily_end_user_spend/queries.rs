pub(super) async fn customers_for_key_defaults(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_end_user_spend/queries/customers_for_key_defaults.sql",
        user_ids,
        budget_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn upsert_daily_end_user(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_end_user_spend/queries/upsert_daily_end_user.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
