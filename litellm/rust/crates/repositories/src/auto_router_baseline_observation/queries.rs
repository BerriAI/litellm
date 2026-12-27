pub(super) async fn observation_page(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
    after_revision: i64,
    cursor: Option<f64>,
    page_size: i32,
    withdraw_from: Option<f64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/auto_router_baseline_observation/queries/observation_page.sql",
        scope,
        after_revision,
        cursor,
        page_size,
        withdraw_from
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn create_comparison(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
    api_key: &str,
    session_id: &str,
    router_name: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/create_comparison.sql",
        scope,
        api_key,
        session_id,
        router_name
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_comparison(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/auto_router_baseline_observation/queries/lock_comparison.sql",
        scope
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn append_observation(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
    scope: &str,
    started_at: f64,
    revision: i64,
    data: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/append_observation.sql",
        request_id,
        scope,
        started_at,
        revision,
        data
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn flag_conflict(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
    scope: &str,
    data: &serde_json::value::RawValue,
    revision: i64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/flag_conflict.sql",
        request_id,
        scope,
        sqlx::types::Json(data) as _,
        revision
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn read_conflict(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
    scope: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/auto_router_baseline_observation/queries/read_conflict.sql",
        request_id,
        scope
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn advance_revision(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
    revision: i64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/advance_revision.sql",
        scope,
        revision
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn unpublished(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/auto_router_baseline_observation/queries/unpublished.sql",
        scope
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn changed_since(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
    revision: i64,
    started_at: Option<f64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/auto_router_baseline_observation/queries/changed_since.sql",
        scope,
        revision,
        started_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn publish_revision(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
    history: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/publish_revision.sql",
        scope,
        history
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn retire_scopes(
    executor: impl sqlx::PgExecutor<'_>,
    cutoff: chrono::DateTime<chrono::Utc>,
    batch_size: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/retire_scopes.sql",
        cutoff,
        batch_size
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn remove_observations(
    executor: impl sqlx::PgExecutor<'_>,
    cutoff: chrono::DateTime<chrono::Utc>,
    batch_size: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/remove_observations.sql",
        cutoff,
        batch_size
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn claim_dirty(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/auto_router_baseline_observation/queries/claim_dirty.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn publish_logs(
    executor: impl sqlx::PgExecutor<'_>,
    changes: &serde_json::value::RawValue,
    unstored: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/publish_logs.sql",
        sqlx::types::Json(changes) as _,
        sqlx::types::Json(unstored) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn publish_sessions(
    executor: impl sqlx::PgExecutor<'_>,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/publish_sessions.sql",
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn publish_user_sessions(
    executor: impl sqlx::PgExecutor<'_>,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/publish_user_sessions.sql",
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn publish_days(
    executor: impl sqlx::PgExecutor<'_>,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/publish_days.sql",
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn publish_observations(
    executor: impl sqlx::PgExecutor<'_>,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/auto_router_baseline_observation/queries/publish_observations.sql",
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
