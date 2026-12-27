pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/policy/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn record_by_policy_id(
    executor: impl sqlx::PgExecutor<'_>,
    policy_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/policy/queries/record_by_policy_id.sql", policy_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn first_record_by_policy_name_and_version_status(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
    version_status: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/first_record_by_policy_name_and_version_status.sql",
        policy_name,
        version_status
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_policy_name_by_version_number_desc(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/first_record_by_policy_name_by_version_number_desc.sql",
        policy_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_policy_name_by_version_number_desc(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/records_by_policy_name_by_version_number_desc.sql",
        policy_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_version_status_in_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    version_status_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/records_by_version_status_in_by_created_at_desc.sql",
        version_status_in
    )
    .fetch_all(executor)
    .await?)
}
