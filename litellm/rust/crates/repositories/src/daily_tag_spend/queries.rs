pub(super) async fn upsert_daily_tag(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_tag_spend/queries/upsert_daily_tag.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn tag_activity(
    executor: impl sqlx::PgExecutor<'_>,
    api_keys: Option<&[String]>,
    start_date: Option<&str>,
    end_date: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/tag_activity.sql",
        api_keys,
        start_date,
        end_date
    )
    .fetch_all(executor)
    .await?)
}
