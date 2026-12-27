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

pub(super) async fn chat_for_update(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
    chat_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/chat_ui_conversation/queries/chat_for_update.sql",
        owner,
        chat_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn chat_for_share(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
    chat_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/chat_ui_conversation/queries/chat_for_share.sql",
        owner,
        chat_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_owned_chat(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
    chat_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/chat_ui_conversation/queries/delete_owned_chat.sql",
        owner,
        chat_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn save_chat(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SaveChatParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::SaveChatParams {
        owner,
        chat_id,
        title,
        default_model,
        agent_id,
        pinned,
        archived,
        revision,
        context_id,
        task_id,
        active,
    } = input;
    Ok(sqlx::query_file!(
        "src/chat_ui_conversation/queries/save_chat.sql",
        owner,
        chat_id,
        title,
        default_model,
        agent_id,
        pinned,
        archived,
        revision,
        context_id,
        task_id,
        active.map(sqlx::types::Json) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
