pub(super) async fn store_provider_bill(
    executor: impl sqlx::PgExecutor<'_>,
    provider: &str,
    days: &[String],
    spend: &[f64],
    scope: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/provider_daily_billed_spend/queries/store_provider_bill.sql",
        provider,
        days,
        spend,
        scope
    )
    .execute(executor)
    .await?
    .rows_affected())
}
