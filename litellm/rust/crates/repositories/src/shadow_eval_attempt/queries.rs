pub(super) async fn first_record_by_job_id_in_and_outcome_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    job_id_in: &[String],
    outcome: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/shadow_eval_attempt/queries/first_record_by_job_id_in_and_outcome_by_created_at_desc.sql", job_id_in, outcome).fetch_optional(executor).await?)
}
