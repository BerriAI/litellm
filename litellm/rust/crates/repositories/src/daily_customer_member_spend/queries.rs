pub(super) async fn upsert_daily_customer_member(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_customer_member_spend/queries/upsert_daily_customer_member.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
