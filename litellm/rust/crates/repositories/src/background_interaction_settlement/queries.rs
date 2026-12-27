pub(super) async fn claim_interaction(
    executor: impl sqlx::PgExecutor<'_>,
    interaction_id: &str,
    claimed_by: &str,
    now: chrono::DateTime<chrono::Utc>,
    expired_before: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_interaction_settlement/queries/claim_interaction.sql",
        interaction_id,
        claimed_by,
        now,
        expired_before
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn interaction_settlement(
    executor: impl sqlx::PgExecutor<'_>,
    interaction_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/background_interaction_settlement/queries/interaction_settlement.sql",
        interaction_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn settle_interaction(
    executor: impl sqlx::PgExecutor<'_>,
    interaction_id: &str,
    now: chrono::DateTime<chrono::Utc>,
    outcome: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_interaction_settlement/queries/settle_interaction.sql",
        interaction_id,
        now,
        outcome
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn register_interaction(
    executor: impl sqlx::PgExecutor<'_>,
    interaction_id: &str,
    provider: &str,
    create_context: &serde_json::value::RawValue,
    created_at: chrono::DateTime<chrono::Utc>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/background_interaction_settlement/queries/register_interaction.sql",
        interaction_id,
        provider,
        sqlx::types::Json(create_context) as _,
        created_at
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn renew_interaction(
    executor: impl sqlx::PgExecutor<'_>,
    interaction_id: &str,
    claimed_by: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_interaction_settlement/queries/renew_interaction.sql",
        interaction_id,
        claimed_by,
        now
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn unsettled_interactions(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/background_interaction_settlement/queries/unsettled_interactions.sql"
    )
    .fetch_all(executor)
    .await?)
}
