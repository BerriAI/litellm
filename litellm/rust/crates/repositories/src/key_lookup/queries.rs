//! Lookups of `LiteLLM_VerificationToken` rows by alias, user, team and project, each answering only what its caller
//! checks.

use serde::Serialize;
use sqlx::PgExecutor;

use litellm_db::Error;

use crate::RawJson;

/// The throughput a key of a team takes from the team's own limits. `metadata` holds its limits per model.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct KeyLimits {
    pub token: String,
    pub tpm_limit: Option<i64>,
    pub rpm_limit: Option<i64>,
    pub metadata: RawJson,
}

/// Whether a key other than `except_token` has the alias `key_alias`.
pub(super) async fn key_alias_in_use(
    executor: impl PgExecutor<'_>,
    key_alias: &str,
    except_token: Option<&str>,
) -> Result<bool, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/key_alias_in_use.sql",
        key_alias,
        except_token
    )
    .fetch_one(executor)
    .await?)
}

/// The hash of every key `user_id` owns, in no particular order.
pub(super) async fn find_user_tokens(
    executor: impl PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<String>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/find_user_tokens.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn count_project_keys(
    executor: impl PgExecutor<'_>,
    project_id: &str,
) -> Result<i64, Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/count_project_keys.sql", project_id)
            .fetch_one(executor)
            .await?,
    )
}

/// The limits of every key of `team_id`, in no particular order.
pub(super) async fn find_team_key_limits(
    executor: impl PgExecutor<'_>,
    team_id: &str,
) -> Result<Vec<KeyLimits>, Error> {
    Ok(sqlx::query_file_as!(
        KeyLimits,
        "src/key_lookup/queries/find_team_key_limits.sql",
        team_id
    )
    .fetch_all(executor)
    .await?)
}

/// The hash of the newest key `user_id` owns in `team_id` that never expires, is not blocked, is not a UI session
/// of `ui_session_team_id`, and was not registered by JWT auth itself.
pub(super) async fn find_newest_reusable_token(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    team_id: Option<&str>,
    ui_session_team_id: &str,
) -> Result<Option<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/find_newest_reusable_token.sql",
        user_id,
        team_id,
        ui_session_team_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/record_by_token.sql", token)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_agent_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_agent_id_in.sql",
        agent_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_team_id_and_expires_lt_take(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    expires_lt: chrono::DateTime<chrono::Utc>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_team_id_and_expires_lt_take.sql",
        team_id,
        expires_lt,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_token_in(
    executor: impl sqlx::PgExecutor<'_>,
    token_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/records_by_token_in.sql", token_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_organization_id.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_token_with_object_permission(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/record_by_token_with_object_permission.sql",
        token
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_key_alias_take(
    executor: impl sqlx::PgExecutor<'_>,
    key_alias: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_key_alias_take.sql",
        key_alias,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_key_id_with_object_permission(
    executor: impl sqlx::PgExecutor<'_>,
    key_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/record_by_key_id_with_object_permission.sql",
        key_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_team_id_and_token_in(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    token_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_team_id_and_token_in.sql",
        team_id,
        token_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_key_alias_in(
    executor: impl sqlx::PgExecutor<'_>,
    key_alias_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_key_alias_in.sql",
        key_alias_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_key_id(
    executor: impl sqlx::PgExecutor<'_>,
    key_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/record_by_key_id.sql", key_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_by_token_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/record_by_token_with_budget.sql",
        token
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_key_alias_in_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    key_alias_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_key_alias_in_with_budget.sql",
        key_alias_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_team_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    team_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_team_id_in.sql",
        team_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/records_by_team_id.sql", team_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/records_by_user_id.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_team_id_in_by_created_at_desc_take(
    executor: impl sqlx::PgExecutor<'_>,
    team_id_in: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_team_id_in_by_created_at_desc_take.sql",
        team_id_in,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc_take(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_created_at_desc_take.sql",
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_user_id_with_budget.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_team_id_with_budget_take(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    take: Option<i64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_team_id_with_budget_take.sql",
        team_id,
        take
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_key_alias(
    executor: impl sqlx::PgExecutor<'_>,
    key_alias: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/records_by_key_alias.sql", key_alias)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn delete_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/delete_by_token.sql", token)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_rotation(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    rotation_count: Option<i32>,
    last_rotation_at: Option<chrono::DateTime<chrono::Utc>>,
    key_rotation_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/record_rotation.sql",
        token,
        rotation_count,
        last_rotation_at,
        key_rotation_at
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_spend_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    spend: f64,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/update_spend_by_token.sql",
        token,
        spend
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_blocked_and_metadata_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    blocked: Option<bool>,
    metadata: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/update_blocked_and_metadata_by_token.sql",
        token,
        blocked,
        sqlx::types::Json(metadata) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_rows_object_permission_id_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    object_permission_id: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/update_rows_object_permission_id_by_token.sql",
        token,
        object_permission_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn app_resource_page(
    executor: impl sqlx::PgExecutor<'_>,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/app_resource_page.sql", skip, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn assign_missing_key_id(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    key_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/assign_missing_key_id.sql",
        token,
        key_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn key_default_tiers(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/key_default_tiers.sql", budget_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_user_id_and_blocked(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    blocked: bool,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_user_id_and_blocked.sql",
        user_id,
        blocked
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_and_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/records_by_user_id_and_team_id.sql",
        user_id,
        team_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_rows_by_token_in(
    executor: impl sqlx::PgExecutor<'_>,
    tokens: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/key_lookup/queries/delete_rows_by_token_in.sql", tokens)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn delete_rows_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/key_lookup/queries/delete_rows_by_token.sql", token)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn unblocked_keys_by_user(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/unblocked_keys_by_user.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_key_allowlists(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/lock_key_allowlists.sql", model_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn revoke_agent_keys(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/key_lookup/queries/revoke_agent_keys.sql", agent_id)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    cost: f64,
    active_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/increment_spend.sql",
        token,
        cost,
        active_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn count_outside_project_team(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
    team_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/count_outside_project_team.sql",
        project_id,
        team_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn lock_organization_keys(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/lock_organization_keys.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_for_organization(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/delete_for_organization.sql",
        organization_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn window_limits_page(
    executor: impl sqlx::PgExecutor<'_>,
    cursor: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/window_limits_page.sql",
        cursor,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn current_window_limits(
    executor: impl sqlx::PgExecutor<'_>,
    row_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/current_window_limits.sql", row_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn compare_window_limits(
    executor: impl sqlx::PgExecutor<'_>,
    row_id: &str,
    expected_json: &str,
    updated_json: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/compare_window_limits.sql",
        row_id,
        expected_json,
        updated_json
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn rows_for_spend_reset(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/rows_for_spend_reset.sql",
        budget_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn reset_linked_spend(
    executor: impl sqlx::PgExecutor<'_>,
    budgets: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/reset_linked_spend.sql",
        sqlx::types::Json(budgets) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_reset_rows(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/key_lookup/queries/lock_reset_rows.sql", budget_ids)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn reset_spend_page(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/reset_spend_page.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn creator_billing_details(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/creator_billing_details.sql", token)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn current_digest_details(
    executor: impl sqlx::PgExecutor<'_>,
    digests: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/current_digest_details.sql", digests)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn global_reset_keys(
    executor: impl sqlx::PgExecutor<'_>,
    after: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/global_reset_keys.sql", after, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_keys_for_global_reset(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/key_lookup/queries/lock_keys_for_global_reset.sql")
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn reset_all_key_spend(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/key_lookup/queries/reset_all_key_spend.sql")
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn collection_entities(
    executor: impl sqlx::PgExecutor<'_>,
    entities: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/collection_entities.sql",
        sqlx::types::Json(entities) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn collection_rules(
    executor: impl sqlx::PgExecutor<'_>,
    settings: &serde_json::value::RawValue,
    take: i64,
    skip: i64,
    kind: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/collection_rules.sql",
        sqlx::types::Json(settings) as _,
        take,
        skip,
        kind
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn owner_collection_keys(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
    dashboard_team: &str,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/owner_collection_keys.sql",
        owner,
        dashboard_team,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn model_key_state(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    key_alias: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/model_key_state.sql",
        token,
        key_alias
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_model_key(
    executor: impl sqlx::PgExecutor<'_>,
    identity: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/lock_model_key.sql", identity)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/insert_with_budget.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn lock_tokens_for_delete(
    executor: impl sqlx::PgExecutor<'_>,
    tokens: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/lock_tokens_for_delete.sql", tokens)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn remove_owned_keys(
    executor: impl sqlx::PgExecutor<'_>,
    tokens: &[String],
    owner: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/remove_owned_keys.sql",
        tokens,
        owner
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_team_keys_for_delete(
    executor: impl sqlx::PgExecutor<'_>,
    teams: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/lock_team_keys_for_delete.sql",
        teams
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn remove_team_keys(
    executor: impl sqlx::PgExecutor<'_>,
    teams: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/key_lookup/queries/remove_team_keys.sql", teams)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn expiring_budget_keys(
    executor: impl sqlx::PgExecutor<'_>,
    expires: chrono::DateTime<chrono::Utc>,
    reset_at: chrono::DateTime<chrono::Utc>,
    take: Option<i32>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/expiring_budget_keys.sql",
        expires,
        reset_at,
        take
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn keys_by_spend(
    executor: impl sqlx::PgExecutor<'_>,
    tokens: Option<&[String]>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/keys_by_spend.sql", tokens)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn first_matching_record(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/first_matching_record.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/first_record_by_token.sql", token)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn insert_key_if_new(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/insert_key_if_new.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn change_with_permission(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/change_with_permission.sql",
        token,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn change_key(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/change_key.sql",
        token,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn keys_due_for_alert(
    executor: impl sqlx::PgExecutor<'_>,
    now: chrono::DateTime<chrono::Utc>,
    ceiling: chrono::DateTime<chrono::Utc>,
    default_cutoff: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/keys_due_for_alert.sql",
        now,
        ceiling,
        default_cutoff
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn keys_due_for_rotation(
    executor: impl sqlx::PgExecutor<'_>,
    through: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/keys_due_for_rotation.sql", through)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn replace_key_groups(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/replace_key_groups.sql",
        token,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn keys_in_group(
    executor: impl sqlx::PgExecutor<'_>,
    group_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/keys_in_group.sql", group_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn matching_aliases(
    executor: impl sqlx::PgExecutor<'_>,
    exact: &[String],
    prefixes: &[String],
    max_rows: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/matching_aliases.sql",
        exact,
        prefixes,
        max_rows
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn legacy_access_counts(
    executor: impl sqlx::PgExecutor<'_>,
    management_route: &str,
    info_route: &str,
    all_team_models: &str,
    ui_team: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/legacy_access_counts.sql",
        management_route,
        info_route,
        all_team_models,
        ui_team
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn model_alias_warnings(
    executor: impl sqlx::PgExecutor<'_>,
    aliases: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/model_alias_warnings.sql",
        aliases,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn callback_metadata(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/callback_metadata.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn key_counts_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
    excluded_team: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/key_counts_by_user_id.sql",
        user_ids,
        excluded_team
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn key_counts_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/key_counts_by_team_id.sql", team_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn team_user_keys(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    user_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/team_user_keys.sql",
        team_id,
        user_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_team_user_keys(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/delete_team_user_keys.sql",
        team_id,
        user_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn remove_keys_for_users(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/remove_keys_for_users.sql", user_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn remove_keys_for_team_users(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    user_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/remove_keys_for_team_users.sql",
        team_id,
        user_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_key_window_settings(
    executor: impl sqlx::PgExecutor<'_>,
    row_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/lock_key_window_settings.sql",
        row_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn release_inactive_alias(
    executor: impl sqlx::PgExecutor<'_>,
    key_alias: &str,
    team_id: &str,
    user_id: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/release_inactive_alias.sql",
        key_alias,
        team_id,
        user_id,
        now
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_unassigned_key(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    team_id: Option<&str>,
    models: &[String],
    max_budget: Option<f64>,
    permission_id: Option<&str>,
) -> Result<bool, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/lock_unassigned_key.sql",
        token,
        team_id,
        models,
        max_budget,
        permission_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn rotate_key(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    changes: &serde_json::value::RawValue,
    new_token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/rotate_key.sql",
        token,
        sqlx::types::Json(changes) as _,
        new_token
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn active_team_user_keys(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    now: chrono::DateTime<chrono::Utc>,
    user_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/active_team_user_keys.sql",
        team_id,
        now,
        user_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn active_team_keys(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    now: chrono::DateTime<chrono::Utc>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/active_team_keys.sql",
        team_id,
        now,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn change_fleet_limits(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
    changes: &serde_json::value::RawValue,
    key_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/key_lookup/queries/change_fleet_limits.sql",
        token,
        sqlx::types::Json(changes) as _,
        key_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn fleet_key_matches(
    executor: impl sqlx::PgExecutor<'_>,
    key_alias: Option<&str>,
    key_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/fleet_key_matches.sql",
        key_alias,
        key_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn fleet_key_page(
    executor: impl sqlx::PgExecutor<'_>,
    after: Option<&str>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/key_lookup/queries/fleet_key_page.sql", after, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn count_visible_aliases(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CountVisibleAliasesParams<'_>,
) -> Result<i64, litellm_db::Error> {
    let super::CountVisibleAliasesParams {
        session_team,
        admin,
        user_id,
        teams,
        search,
        team_id,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/count_visible_aliases.sql",
        session_team,
        admin,
        user_id,
        teams,
        search,
        team_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn visible_aliases(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::VisibleAliasesParams<'_>,
) -> Result<Vec<String>, litellm_db::Error> {
    let super::VisibleAliasesParams {
        session_team,
        admin,
        user_id,
        teams,
        search,
        team_id,
        take,
        skip,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/visible_aliases.sql",
        session_team,
        admin,
        user_id,
        teams,
        search,
        team_id,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn listed_keys(
    executor: impl sqlx::PgExecutor<'_>,
    filters: &crate::KeyListFilters,
    ordering: &str,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/listed_keys.sql",
        &filters.session_team,
        filters.user_id.as_deref(),
        filters.organization_id.as_deref(),
        filters.exclude_team_id.as_deref(),
        &filters.admin_team_ids,
        filters.member_team_ids.as_deref(),
        filters.include_created_by_keys,
        filters.user_substring,
        filters.team_id.as_deref(),
        filters.project_id.as_deref(),
        filters.access_group_id.as_deref(),
        filters.agent_id.as_deref(),
        filters.key_hash.as_deref(),
        filters.key_alias.as_deref(),
        filters.alias_substring,
        filters.search.as_deref(),
        filters.expires_filter.as_deref(),
        filters.status.as_deref(),
        filters.checked_at,
        ordering,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn count_listed_keys(
    executor: impl sqlx::PgExecutor<'_>,
    filters: &crate::KeyListFilters,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/key_lookup/queries/count_listed_keys.sql",
        &filters.session_team,
        filters.user_id.as_deref(),
        filters.organization_id.as_deref(),
        filters.exclude_team_id.as_deref(),
        &filters.admin_team_ids,
        filters.member_team_ids.as_deref(),
        filters.include_created_by_keys,
        filters.user_substring,
        filters.team_id.as_deref(),
        filters.project_id.as_deref(),
        filters.access_group_id.as_deref(),
        filters.agent_id.as_deref(),
        filters.key_hash.as_deref(),
        filters.key_alias.as_deref(),
        filters.alias_substring,
        filters.search.as_deref(),
        filters.expires_filter.as_deref(),
        filters.status.as_deref(),
        filters.checked_at
    )
    .fetch_one(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{
        count_project_keys, find_newest_reusable_token, find_team_key_limits, find_user_tokens,
        key_alias_in_use,
    };
    use crate::test_support::database_pool;

    async fn insert_keys(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_ProjectTable" (project_id, created_by, updated_by)
            VALUES ('lookup-project', 'admin', 'admin')
            "#,
        )
        .execute(&mut **tx)
        .await;
        result?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_VerificationToken" (
                token, key_alias, user_id, team_id, project_id, tpm_limit, rpm_limit, metadata, blocked, expires,
                created_at
            )
            VALUES
                ('oldest', 'ключ', 'lookup-user', NULL, 'lookup-project', NULL, NULL, '{}', NULL, NULL, '2026-11-01'),
                ('newer', 'shared', 'lookup-user', NULL, NULL, NULL, NULL, '{}', false, NULL, '2026-11-02'),
                ('auto', 'shared', 'lookup-user', NULL, NULL, NULL, NULL, '{"auto_registered": true}', NULL, NULL, '2026-11-03'),
                ('auto-text', NULL, 'lookup-user', NULL, NULL, NULL, NULL, '"{\"auto_registered\": true}"', NULL, NULL, '2026-11-04'),
                ('blocked', NULL, 'lookup-user', NULL, NULL, NULL, NULL, '{}', true, NULL, '2026-11-05'),
                ('expiring', NULL, 'lookup-user', NULL, NULL, NULL, NULL, '{}', NULL, '2999-01-01', '2026-11-06'),
                ('in-team', NULL, 'lookup-user', 'lookup-team', 'lookup-project', 9007199254740993, 5, '{"model_rpm_limit": {"gpt": 1}}', NULL, NULL, '2026-11-07'),
                ('session', NULL, 'lookup-user', 'ui-session', NULL, NULL, NULL, '{}', NULL, NULL, '2026-11-08'),
                ('unowned', NULL, NULL, 'lookup-team', NULL, NULL, NULL, '{}', NULL, NULL, NULL),
                ('text-metadata', NULL, NULL, 'text-team', NULL, NULL, NULL, '"{\"model_rpm_limit\": {\"gpt\": 2}}"', NULL, NULL, NULL),
                ('list-metadata', NULL, NULL, 'list-team', NULL, NULL, NULL, '[1]', NULL, NULL, NULL)
            "#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[case::taken("shared", None, true)]
    #[case::taken_by_another("shared", Some("newer"), true)]
    #[case::unicode("ключ", None, true)]
    #[case::only_the_excepted_key_has_it("ключ", Some("oldest"), false)]
    #[case::free("free", None, false)]
    #[case::other_case("Shared", None, false)]
    #[case::empty("", None, false)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn alias_is_in_use_when_another_key_has_it(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] key_alias: &str,
        #[case] except_token: Option<&str>,
        #[case] expected: bool,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_keys(&mut tx).await?;

        assert_eq!(
            key_alias_in_use(&mut *tx, key_alias, except_token).await?,
            expected
        );
        Ok(())
    }

    #[rstest]
    #[case::no_team("lookup-user", None, Some("newer"))]
    #[case::in_team("lookup-user", Some("lookup-team"), Some("in-team"))]
    #[case::ui_session("lookup-user", Some("ui-session"), None)]
    #[case::team_without_a_key("lookup-user", Some("other-team"), None)]
    #[case::unknown_user("nobody", None, None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn newest_reusable_token_skips_keys_jwt_auth_must_not_hand_out(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] user_id: &str,
        #[case] team_id: Option<&str>,
        #[case] expected: Option<&str>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_keys(&mut tx).await?;

        let found = find_newest_reusable_token(&mut *tx, user_id, team_id, "ui-session").await?;

        assert_eq!(found.as_deref(), expected);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn lookups_by_owner_answer_only_that_owners_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_keys(&mut tx).await?;

        let mut limits = find_team_key_limits(&mut *tx, "lookup-team").await?;
        limits.sort_by(|left, right| left.token.cmp(&right.token));

        assert_eq!(find_user_tokens(&mut *tx, "lookup-user").await?.len(), 8);
        assert_eq!(
            find_user_tokens(&mut *tx, "nobody").await?,
            Vec::<String>::new()
        );
        assert_eq!(count_project_keys(&mut *tx, "lookup-project").await?, 2);
        assert_eq!(count_project_keys(&mut *tx, "no-project").await?, 0);
        assert_eq!(
            limits
                .iter()
                .map(|key| (
                    key.token.as_str(),
                    key.tpm_limit,
                    key.rpm_limit,
                    key.metadata.get()
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    "in-team",
                    Some(9_007_199_254_740_993),
                    Some(5),
                    r#"{"model_rpm_limit": {"gpt": 1}}"#
                ),
                ("unowned", None, None, "{}"),
            ]
        );
        Ok(())
    }

    #[rstest]
    #[case::metadata_stored_as_json_text("text-team", r#"{"model_rpm_limit": {"gpt": 2}}"#)]
    #[case::metadata_that_is_no_object("list-team", "{}")]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_team_keys_limits_are_read_however_its_metadata_was_stored(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] team_id: &str,
        #[case] metadata: &str,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_keys(&mut tx).await?;

        let limits = find_team_key_limits(&mut *tx, team_id).await?;

        assert_eq!(
            limits
                .iter()
                .map(|key| key.metadata.get())
                .collect::<Vec<_>>(),
            [metadata]
        );
        Ok(())
    }
}

#[cfg(test)]
mod record_reads {
    use crate::test_support::{database_pool, projected_record, seed_record};
    use rstest::rstest;
    use sqlx::PgPool;
    use std::error::Error;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn key_lookup_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                WITH budget_row AS (
                    INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "budget_id"
                ),
                organization_row AS (
                    INSERT INTO "LiteLLM_OrganizationTable" (
                            "organization_id", "organization_alias", "budget_id", "created_by",
                            "updated_by"
                        )
                    VALUES (
                            $1::text, $1::text, $1::text, $1::text,
                            $1::text
                        )
                    RETURNING "organization_id"
                ),
                object_permission_row AS (
                    INSERT INTO "LiteLLM_ObjectPermissionTable" ("object_permission_id")
                    VALUES ($1::text)
                    RETURNING "object_permission_id"
                ),
                key_lookup_row AS (
                    INSERT INTO "LiteLLM_VerificationToken" (
                            "key_id", "token", "key_alias", "expires",
                            "aliases", "user_id", "team_id", "agent_id",
                            "budget_id", "organization_id", "object_permission_id"
                        )
                    VALUES (
                            $1::text, $1::text, $1::text, TIMESTAMP '2026-01-02 10:11:12.345',
                            '{"text":"A, 한","values":[null,2]}'::jsonb, $1::text, $1::text, $1::text,
                            $1::text, $1::text, $1::text
                        )
                    RETURNING "key_id"
                )
                SELECT "key_id"::text FROM key_lookup_row
            "#, &key).await?;
        let row = projected_record(super::record_by_token(&mut *tx, &key).await?, "key_id", &id)?;
        let data: serde_json::Value =
            serde_json::from_str(row["aliases"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(super::record_by_token(&mut *tx, "missing").await?.is_none());
        projected_record(
            super::records_by_agent_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_agent_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_team_id_and_expires_lt_take(
                &mut *tx,
                &key,
                "2026-01-04T00:00:00Z".parse()?,
                100000,
            )
            .await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_team_id_and_expires_lt_take(
                &mut *tx,
                "missing",
                "2026-01-04T00:00:00Z".parse()?,
                100000
            )
            .await?
            .is_empty()
        );
        projected_record(
            super::records_by_token_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "key_id",
            &id,
        )?;
        assert!(super::records_by_token_in(&mut *tx, &[]).await?.is_empty());
        projected_record(
            super::records_by_organization_id(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_organization_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        let row = projected_record(
            super::record_by_token_with_object_permission(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        assert!(
            super::record_by_token_with_object_permission(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_key_alias_take(&mut *tx, &key, 100000).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_key_alias_take(&mut *tx, "missing", 100000)
                .await?
                .is_empty()
        );
        let row = projected_record(
            super::record_by_key_id_with_object_permission(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        assert!(
            super::record_by_key_id_with_object_permission(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_team_id_and_token_in(&mut *tx, &key, std::slice::from_ref(&key))
                .await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_team_id_and_token_in(&mut *tx, "missing", std::slice::from_ref(&key))
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_key_alias_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_key_alias_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::record_by_key_id(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::record_by_key_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        let row = projected_record(
            super::record_by_token_with_budget(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert!(
            super::record_by_token_with_budget(&mut *tx, "missing")
                .await?
                .is_none()
        );
        let row = projected_record(
            super::records_by_key_alias_in_with_budget(&mut *tx, std::slice::from_ref(&key))
                .await?,
            "key_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        projected_record(
            super::records_by_team_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_team_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_team_id(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_team_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_user_id(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert!(
            super::records_by_user_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_team_id_in_by_created_at_desc_take(
                &mut *tx,
                std::slice::from_ref(&key),
                100000,
            )
            .await?,
            "key_id",
            &id,
        )?;
        projected_record(
            super::records_by_created_at_desc_take(&mut *tx, 100000).await?,
            "key_id",
            &id,
        )?;
        let row = projected_record(
            super::records_by_user_id_with_budget(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        let row = projected_record(
            super::records_by_team_id_with_budget_take(&mut *tx, &key, None).await?,
            "key_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        projected_record(
            super::records_by_key_alias(&mut *tx, &key).await?,
            "key_id",
            &id,
        )?;
        Ok(())
    }
}
