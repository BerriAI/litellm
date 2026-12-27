pub(super) async fn open_team_agent_ids(
    executor: impl sqlx::PgExecutor<'_>,
    agent_ids: &[String],
    team_ids: &[String],
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/open_team_agent_ids.sql",
        agent_ids,
        team_ids,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn append_agent_version(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::AppendAgentVersionParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::AppendAgentVersionParams {
        revision_id,
        agent_id,
        kind,
        made_from,
        version,
        actor,
        saved_at,
        decision_by,
        config,
        restored_from,
    } = input;
    Ok(sqlx::query_file!(
        "src/agent_revision/queries/append_agent_version.sql",
        revision_id,
        agent_id,
        kind,
        made_from,
        version,
        actor,
        saved_at,
        decision_by,
        config,
        restored_from
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn version_config(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    version: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/version_config.sql",
        agent_id,
        version
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn deploy_proposal(
    executor: impl sqlx::PgExecutor<'_>,
    proposal_id: &str,
    version: i32,
    actor: &str,
    note: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/agent_revision/queries/deploy_proposal.sql",
        proposal_id,
        version,
        actor,
        note
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn close_proposal(
    executor: impl sqlx::PgExecutor<'_>,
    proposal_id: &str,
    actor: &str,
    status: &str,
    note: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/close_proposal.sql",
        proposal_id,
        actor,
        status,
        note
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn get_own_change(
    executor: impl sqlx::PgExecutor<'_>,
    change_id: &str,
    actor: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/get_own_change.sql",
        change_id,
        actor
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn get_admin_change(
    executor: impl sqlx::PgExecutor<'_>,
    change_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent_revision/queries/get_admin_change.sql", change_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_own_change(
    executor: impl sqlx::PgExecutor<'_>,
    change_id: &str,
    actor: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/lock_own_change.sql",
        change_id,
        actor
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_admin_change(
    executor: impl sqlx::PgExecutor<'_>,
    change_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/lock_admin_change.sql",
        change_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn change_at_version(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    version: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/change_at_version.sql",
        agent_id,
        version
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn propose_change(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::ProposeChangeParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::ProposeChangeParams {
        change_id,
        agent_id,
        kind,
        made_from,
        team_id,
        team_created_at,
        actor,
        config,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/propose_change.sql",
        change_id,
        agent_id,
        kind,
        made_from,
        team_id,
        team_created_at,
        actor,
        config
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn change_versions(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    before: Option<i32>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/change_versions.sql",
        agent_id,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn recent_changes(
    executor: impl sqlx::PgExecutor<'_>,
    kinds: &[String],
    status: Option<&str>,
    agent_id: Option<&str>,
    before: Option<chrono::DateTime<chrono::Utc>>,
    change_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/recent_changes.sql",
        kinds,
        status,
        agent_id,
        before,
        change_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn own_change_versions(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    actor: &str,
    before: Option<i32>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/own_change_versions.sql",
        agent_id,
        actor,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn own_recent_changes(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::OwnRecentChangesParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::OwnRecentChangesParams {
        kinds,
        actor,
        status,
        agent_id,
        before,
        change_id,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/own_recent_changes.sql",
        kinds,
        actor,
        status,
        agent_id,
        before,
        change_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn readable_history_fields(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent_revision/queries/readable_history_fields.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn history_page(
    executor: impl sqlx::PgExecutor<'_>,
    after: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent_revision/queries/history_page.sql", after)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn replace_history_config(
    executor: impl sqlx::PgExecutor<'_>,
    replacement: &str,
    record_id: &str,
    original: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/agent_revision/queries/replace_history_config.sql",
        replacement,
        record_id,
        original
    )
    .execute(executor)
    .await?
    .rows_affected())
}
