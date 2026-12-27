pub(super) async fn first_record_by_team_id_by_deleted_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_team/queries/first_record_by_team_id_by_deleted_at_desc.sql",
        team_id
    )
    .fetch_optional(executor)
    .await?)
}
