pub(super) async fn chat_page(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
    cursor: &str,
    page_size: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/chat_ui_conversation/queries/chat_page.sql",
        owner,
        cursor,
        page_size
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_chats_for_principals(
    executor: impl sqlx::PgExecutor<'_>,
    owners: &[String],
    key_hashes: &[String],
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/chat_ui_conversation/queries/delete_chats_for_principals.sql",
        owners,
        key_hashes,
        user_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}
