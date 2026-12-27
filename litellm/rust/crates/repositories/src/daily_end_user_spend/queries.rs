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
