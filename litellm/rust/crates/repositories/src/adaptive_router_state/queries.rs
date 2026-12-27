pub(super) async fn records_by_router_name(
    executor: impl sqlx::PgExecutor<'_>,
    router_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/adaptive_router_state/queries/records_by_router_name.sql",
        router_name
    )
    .fetch_all(executor)
    .await?)
}
