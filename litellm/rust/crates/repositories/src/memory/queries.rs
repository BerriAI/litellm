pub(super) async fn agent_key(
    executor: impl sqlx::PgExecutor<'_>,
    key: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/memory/queries/agent_key.sql", key)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn remove_fact(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::RemoveFactParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::RemoveFactParams {
        viewer,
        agent,
        team,
        grants,
        configured,
        key,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/remove_fact.sql",
        viewer,
        agent,
        team,
        grants,
        configured,
        key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn visible_fact(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::VisibleFactParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::VisibleFactParams {
        viewer,
        agent,
        team,
        grants,
        configured,
        key,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/visible_fact.sql",
        viewer,
        agent,
        team,
        grants,
        configured,
        key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn insert_fact(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::InsertFactParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::InsertFactParams {
        viewer,
        agent,
        team,
        grants,
        configured,
        memory_id,
        content,
        scope,
        scope_id,
        model,
        embedding,
        vector_key,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/insert_fact.sql",
        viewer,
        agent,
        team,
        grants,
        configured,
        memory_id,
        content,
        scope,
        scope_id,
        model,
        embedding,
        vector_key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn update_fact(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::UpdateFactParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::UpdateFactParams {
        viewer,
        agent,
        team,
        grants,
        configured,
        memory_id,
        content,
        scope,
        scope_id,
        model,
        embedding,
        vector_key,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/update_fact.sql",
        viewer,
        agent,
        team,
        grants,
        configured,
        memory_id,
        content,
        scope,
        scope_id,
        model,
        embedding,
        vector_key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn search_facts(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SearchFactsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::SearchFactsParams {
        viewer,
        agent,
        team,
        grants,
        configured,
        scope,
        scope_id,
        query,
        embedding,
        model,
        distances,
        limit,
        offset,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/search_facts.sql",
        viewer,
        agent,
        team,
        grants,
        configured,
        scope,
        scope_id,
        query,
        embedding,
        model,
        distances,
        limit,
        offset
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn list_spaces(
    executor: impl sqlx::PgExecutor<'_>,
    viewer: Option<&str>,
    agent: Option<&str>,
    team: Option<&str>,
    grants: &str,
    configured: bool,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/list_spaces.sql",
        viewer,
        agent,
        team,
        grants,
        configured
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn legacy_by_key(
    executor: impl sqlx::PgExecutor<'_>,
    admin: bool,
    user_id: Option<&str>,
    team_id: Option<&str>,
    key: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/legacy_by_key.sql",
        admin,
        user_id,
        team_id,
        key
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_legacy(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CountLegacyParams<'_>,
) -> Result<i64, litellm_db::Error> {
    let super::CountLegacyParams {
        admin,
        user_id,
        team_id,
        search,
        prefix,
        key,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/count_legacy.sql",
        admin,
        user_id,
        team_id,
        search,
        prefix,
        key
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn legacy_page(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::LegacyPageParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::LegacyPageParams {
        admin,
        user_id,
        team_id,
        search,
        prefix,
        key,
        take,
        skip,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/legacy_page.sql",
        admin,
        user_id,
        team_id,
        search,
        prefix,
        key,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn create_memory(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/create_memory.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn edit_memory(
    executor: impl sqlx::PgExecutor<'_>,
    memory_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/memory/queries/edit_memory.sql",
        memory_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_memory(
    executor: impl sqlx::PgExecutor<'_>,
    memory_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/memory/queries/delete_memory.sql", memory_id)
            .fetch_optional(executor)
            .await?,
    )
}
