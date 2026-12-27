pub(super) async fn first_record_by_api_key_and_session_id_by_last_turn_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    api_key: &str,
    session_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/auto_router_session/queries/first_record_by_api_key_and_session_id_by_last_turn_at_desc.sql", api_key, session_id).fetch_optional(executor).await?)
}
