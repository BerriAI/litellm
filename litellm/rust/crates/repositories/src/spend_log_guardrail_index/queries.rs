pub(super) async fn usage_logs(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_ids: Option<&[String]>,
    policy_id: Option<&str>,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_guardrail_index/queries/usage_logs.sql",
        guardrail_ids,
        policy_id,
        start,
        end,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn usage_log_count(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_ids: Option<&[String]>,
    policy_id: Option<&str>,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_guardrail_index/queries/usage_log_count.sql",
        guardrail_ids,
        policy_id,
        start,
        end
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn index_guardrails(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log_guardrail_index/queries/index_guardrails.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
