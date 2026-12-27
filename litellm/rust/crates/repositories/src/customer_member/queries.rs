pub(super) async fn records_by_parent_team_ids_has_some(
    executor: impl sqlx::PgExecutor<'_>,
    parent_team_ids_has_some: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_parent_team_ids_has_some.sql",
        parent_team_ids_has_some
    )
    .fetch_all(executor)
    .await?)
}
