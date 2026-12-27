pub(super) async fn scan_result(
    executor: impl sqlx::PgExecutor<'_>,
    submission_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/scan_result.sql",
        submission_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_submission_quota(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/lock_submission_quota.sql",
        owner
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn pending_usage(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/skill_submission/queries/pending_usage.sql", owner)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_submission_scan(
    executor: impl sqlx::PgExecutor<'_>,
    submission_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/lock_submission_scan.sql",
        submission_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn visible_submission(
    executor: impl sqlx::PgExecutor<'_>,
    submission_id: &str,
    submitted_by: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/visible_submission.sql",
        submission_id,
        submitted_by
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn visible_submissions(
    executor: impl sqlx::PgExecutor<'_>,
    submitted_by: Option<&str>,
    status: Option<&str>,
    page_size: i64,
    page_offset: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/visible_submissions.sql",
        submitted_by,
        status,
        page_size,
        page_offset
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_submission(
    executor: impl sqlx::PgExecutor<'_>,
    submission_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/lock_submission.sql",
        submission_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/skill_submission/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn owned_submission(
    executor: impl sqlx::PgExecutor<'_>,
    submission_id: &str,
    submitted_by: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/owned_submission.sql",
        submission_id,
        submitted_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn edit_submission(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    changes: &serde_json::value::RawValue,
    archive_content: Option<&[u8]>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/edit_submission.sql",
        record_id,
        sqlx::types::Json(changes) as _,
        archive_content
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn submit_plugin(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
    archive_content: Option<&[u8]>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/submit_plugin.sql",
        sqlx::types::Json(values) as _,
        archive_content
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn withdraw_submission(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    changes: &serde_json::value::RawValue,
    archive_content: Option<&[u8]>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skill_submission/queries/withdraw_submission.sql",
        record_id,
        sqlx::types::Json(changes) as _,
        archive_content
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn store_scan(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/skill_submission/queries/store_scan.sql",
        record_id,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn review_submission(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/skill_submission/queries/review_submission.sql",
        record_id,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?;
    Ok(())
}
