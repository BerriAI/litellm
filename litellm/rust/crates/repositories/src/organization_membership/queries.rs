pub(super) async fn records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/records_by_user_id.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/records_by_user_id_in.sql",
        user_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_and_user_role(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    user_role: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/records_by_user_id_and_user_role.sql",
        user_id,
        user_role
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_and_organization_id_and_user_role(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    organization_id: &str,
    user_role: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/organization_membership/queries/records_by_user_id_and_organization_id_and_user_role.sql", user_id, organization_id, user_role).fetch_all(executor).await?)
}
