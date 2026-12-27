pub(super) async fn count_tool_usage(
    executor: impl sqlx::PgExecutor<'_>,
    tool_name: &str,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_tool_index/queries/count_tool_usage.sql",
        tool_name,
        start,
        end
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn tool_usage(
    executor: impl sqlx::PgExecutor<'_>,
    tool_name: &str,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_tool_index/queries/tool_usage.sql",
        tool_name,
        start,
        end,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn index_tools(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log_tool_index/queries/index_tools.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
