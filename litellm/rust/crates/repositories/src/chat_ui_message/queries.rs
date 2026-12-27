pub(super) async fn append_messages(
    executor: impl sqlx::PgExecutor<'_>,
    chat_id: &str,
    start: i32,
    messages: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/chat_ui_message/queries/append_messages.sql",
        chat_id,
        start,
        sqlx::types::Json(messages) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn load_messages(
    executor: impl sqlx::PgExecutor<'_>,
    chat_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/chat_ui_message/queries/load_messages.sql", chat_id)
            .fetch_all(executor)
            .await?,
    )
}
