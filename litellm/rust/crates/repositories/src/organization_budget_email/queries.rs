pub(super) async fn charged_organizations(
    executor: impl sqlx::PgExecutor<'_>,
    organization_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_budget_email/queries/charged_organizations.sql",
        organization_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn clear_pending_recipient(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
    period: &str,
    percentage: &str,
    attempt: i32,
    digest: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization_budget_email/queries/clear_pending_recipient.sql",
        organization_id,
        period,
        percentage,
        attempt,
        digest
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn record_crossings(
    executor: impl sqlx::PgExecutor<'_>,
    crossings: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization_budget_email/queries/record_crossings.sql",
        sqlx::types::Json(crossings) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn renew_recipient(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
    period: &str,
    percentage: &str,
    attempt: i32,
    digest: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization_budget_email/queries/renew_recipient.sql",
        organization_id,
        period,
        percentage,
        attempt,
        digest
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn prune_crossings(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/organization_budget_email/queries/prune_crossings.sql")
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn reserve_crossings(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/organization_budget_email/queries/reserve_crossings.sql")
            .fetch_all(executor)
            .await?,
    )
}
