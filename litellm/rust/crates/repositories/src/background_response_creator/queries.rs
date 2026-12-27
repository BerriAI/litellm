pub(super) async fn response_creator(
    executor: impl sqlx::PgExecutor<'_>,
    response_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/background_response_creator/queries/response_creator.sql",
        response_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn forget_creator(
    executor: impl sqlx::PgExecutor<'_>,
    response_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_response_creator/queries/forget_creator.sql",
        response_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn prune_creators(
    executor: impl sqlx::PgExecutor<'_>,
    created_before: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_response_creator/queries/prune_creators.sql",
        created_before
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn register_creator(
    executor: impl sqlx::PgExecutor<'_>,
    response_id: &str,
    upstream_url: &str,
    create_context: &serde_json::value::RawValue,
    poll_lease_expires_at: chrono::DateTime<chrono::Utc>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/background_response_creator/queries/register_creator.sql",
        response_id,
        upstream_url,
        sqlx::types::Json(create_context) as _,
        poll_lease_expires_at
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn renew_lease(
    executor: impl sqlx::PgExecutor<'_>,
    response_id: &str,
    until: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_response_creator/queries/renew_lease.sql",
        response_id,
        until
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn take_lease(
    executor: impl sqlx::PgExecutor<'_>,
    response_id: &str,
    now: chrono::DateTime<chrono::Utc>,
    until: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_response_creator/queries/take_lease.sql",
        response_id,
        now,
        until
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn unleased_creators(
    executor: impl sqlx::PgExecutor<'_>,
    created_after: chrono::DateTime<chrono::Utc>,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/background_response_creator/queries/unleased_creators.sql",
        created_after,
        now
    )
    .fetch_all(executor)
    .await?)
}
