pub(super) async fn record_by_skill_id(
    executor: impl sqlx::PgExecutor<'_>,
    skill_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/skills/queries/record_by_skill_id.sql", skill_id)
            .fetch_optional(executor)
            .await?,
    )
}
