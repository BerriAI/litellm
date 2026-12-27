pub(super) async fn record_session_counters(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/adaptive_router_session/queries/record_session_counters.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}
