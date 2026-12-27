pub(super) async fn lock_threads(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    comment_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact_comment/queries/lock_threads.sql",
        artifact_id,
        comment_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn thread(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    comment_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact_comment/queries/thread.sql",
        artifact_id,
        comment_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn comment(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    comment_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact_comment/queries/comment.sql",
        artifact_id,
        comment_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_reply(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    parent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact_comment/queries/first_reply.sql",
        artifact_id,
        parent_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn comment_count(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact_comment/queries/comment_count.sql",
        artifact_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn insert_comment(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact_comment/queries/insert_comment.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn discussion(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/artifact_comment/queries/discussion.sql",
        artifact_id,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn clear_author_and_body(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    comment_id: &str,
    user_id: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/artifact_comment/queries/clear_author_and_body.sql",
        artifact_id,
        comment_id,
        user_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn delete_owned_comment(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    comment_id: &str,
    user_id: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/artifact_comment/queries/delete_owned_comment.sql",
        artifact_id,
        comment_id,
        user_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn delete_empty_thread(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    comment_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/artifact_comment/queries/delete_empty_thread.sql",
        artifact_id,
        comment_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn set_resolved(
    executor: impl sqlx::PgExecutor<'_>,
    artifact_id: &str,
    comment_ids: &[String],
    resolved: bool,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/artifact_comment/queries/set_resolved.sql",
        artifact_id,
        comment_ids,
        resolved
    )
    .execute(executor)
    .await?
    .rows_affected())
}
