pub(super) async fn role_assignments(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role_assignment/queries/role_assignments.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn unassign_role(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    role_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/role_assignment/queries/unassign_role.sql",
        user_id,
        role_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn give_role(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    role_id: &str,
    assigned_by: &str,
    built_in_admins: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/role_assignment/queries/give_role.sql",
        user_id,
        role_id,
        assigned_by,
        built_in_admins
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn assignments_installed(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role_assignment/queries/assignments_installed.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn user_has_assignments(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/role_assignment/queries/user_has_assignments.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}
