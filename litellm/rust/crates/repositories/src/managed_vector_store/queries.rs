pub(super) async fn first_record_by_unified_resource_id(
    executor: impl sqlx::PgExecutor<'_>,
    unified_resource_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store/queries/first_record_by_unified_resource_id.sql",
        unified_resource_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_unified_resource_id(
    executor: impl sqlx::PgExecutor<'_>,
    unified_resource_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store/queries/delete_by_unified_resource_id.sql",
        unified_resource_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn visible_resources(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::VisibleResourcesParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::VisibleResourcesParams {
        admin,
        creator,
        team,
        cursor,
        filters,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store/queries/visible_resources.sql",
        admin,
        creator,
        team,
        cursor,
        filters.map(sqlx::types::Json) as _,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn store_resource(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store/queries/store_resource.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn repoint_store_owner(
    executor: impl sqlx::PgExecutor<'_>,
    previous_owner: &str,
    new_owner: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_vector_store/queries/repoint_store_owner.sql",
        previous_owner,
        new_owner
    )
    .execute(executor)
    .await?
    .rows_affected())
}
