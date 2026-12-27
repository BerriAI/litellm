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

pub(super) async fn stored_billing_totals(
    executor: impl sqlx::PgExecutor<'_>,
    provider: &str,
    start: &str,
    end: &str,
    scope: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/provider_daily_billed_spend/queries/stored_billing_totals.sql",
        provider,
        start,
        end,
        scope
    )
    .fetch_all(executor)
    .await?)
}
