pub(super) async fn add_daily_totals(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_tool_spend/queries/add_daily_totals.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn top_tools(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    take: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tool_spend/queries/top_tools.sql",
        start,
        end,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn daily_for_tools(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    tools: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tool_spend/queries/daily_for_tools.sql",
        start,
        end,
        tools
    )
    .fetch_all(executor)
    .await?)
}
