pub(super) async fn role_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    role_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role/queries/role_by_id.sql", role_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn create_role(
    executor: impl sqlx::PgExecutor<'_>,
    role_id: &str,
    name: &str,
    description: &str,
    permissions: &[String],
    created_by: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/role/queries/create_role.sql",
        role_id,
        name,
        description,
        permissions,
        created_by
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_role_if_unassigned(
    executor: impl sqlx::PgExecutor<'_>,
    role_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role/queries/delete_role_if_unassigned.sql", role_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn held_roles(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role/queries/held_roles.sql", user_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn roles_by_name(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role/queries/roles_by_name.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn update_role(
    executor: impl sqlx::PgExecutor<'_>,
    role_id: &str,
    version: i32,
    name: &str,
    description: &str,
    permissions: &[String],
    updated_by: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/role/queries/update_role.sql",
        role_id,
        version,
        name,
        description,
        permissions,
        updated_by
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_role(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role/queries/user_role.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_role_change(
    executor: impl sqlx::PgExecutor<'_>,
    kind: &str,
    key: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/role/queries/lock_role_change.sql", kind, key)
            .fetch_all(executor)
            .await?,
    )
}
