//! `LiteLLM_TeamTable` reads for auth, by id or by alias, with each team's `LiteLLM_ModelTable` aliases nested in by the SQL,
//! and the statements of a team insert.

use chrono::NaiveDateTime;
use serde::Serialize;
use sqlx::PgExecutor;

use litellm_db::Error;

use super::repository::NewTeam;
use crate::RawJson;
use crate::utc_timestamp::naive_utc;

/// One `LiteLLM_TeamTable` row as auth reads it, with its JSON columns kept opaque for the host's codec.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct Team {
    pub team_id: String,
    pub team_alias: Option<String>,
    pub organization_id: Option<String>,
    pub admins: Vec<String>,
    pub members: Vec<String>,
    pub members_with_roles: RawJson,
    pub metadata: RawJson,
    pub max_budget: Option<f64>,
    pub soft_budget: Option<f64>,
    pub spend: f64,
    pub models: Vec<String>,
    pub max_parallel_requests: Option<i32>,
    pub tpm_limit: Option<i64>,
    pub rpm_limit: Option<i64>,
    pub tpd_limit: Option<i64>,
    pub budget_duration: Option<String>,
    #[serde(with = "crate::utc_timestamp::option")]
    pub budget_reset_at: Option<NaiveDateTime>,
    pub blocked: bool,
    #[serde(with = "crate::utc_timestamp")]
    pub created_at: NaiveDateTime,
    #[serde(with = "crate::utc_timestamp")]
    pub updated_at: NaiveDateTime,
    pub model_spend: RawJson,
    pub model_max_budget: RawJson,
    pub router_settings: Option<RawJson>,
    pub team_member_permissions: Vec<String>,
    pub access_group_ids: Vec<String>,
    pub policies: Vec<String>,
    pub default_team_member_models: Vec<String>,
    pub budget_limits: Option<RawJson>,
    pub model_id: Option<i32>,
    pub allow_team_guardrail_config: bool,
    pub object_permission_id: Option<String>,
    pub litellm_model_table: Option<RawJson>,
}

/// A team and its `members_with_roles`, as stored: a list of members, or `{}` for a team that never had one.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct TeamRoster {
    pub team_id: String,
    pub members_with_roles: RawJson,
}

impl Team {
    /// The `spend` column, what a budget counter for this row is seeded and floored from.
    pub fn spend(&self) -> f64 {
        self.spend
    }
}

/// The team `team_id`, or `None` when no row has that id.
pub(super) async fn find_team(
    executor: impl PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<Team>, Error> {
    Ok(
        sqlx::query_file_as!(Team, "src/team/queries/find_team.sql", team_id)
            .fetch_optional(executor)
            .await?,
    )
}

/// Up to two teams whose alias is `team_alias`, so a caller can tell a unique alias from a shared one.
pub(super) async fn find_teams_by_alias(
    executor: impl PgExecutor<'_>,
    team_alias: &str,
) -> Result<Vec<Team>, Error> {
    Ok(
        sqlx::query_file_as!(Team, "src/team/queries/find_teams_by_alias.sql", team_alias)
            .fetch_all(executor)
            .await?,
    )
}

/// The roster of every team of `organization_id`, in no particular order.
pub(super) async fn find_organization_team_rosters(
    executor: impl PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<TeamRoster>, Error> {
    Ok(sqlx::query_file_as!(
        TeamRoster,
        "src/team/queries/find_organization_team_rosters.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

/// Inserts `team`, or nothing when its id is already taken; the id when this call stored it.
pub(super) async fn insert_team(
    executor: impl PgExecutor<'_>,
    team: &NewTeam,
) -> Result<Option<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/insert_team.sql",
        team.team_id,
        team.organization_id.as_deref(),
        team.max_budget,
        team.budget_duration.as_deref(),
        team.budget_reset_at.and_then(naive_utc),
        team.tpm_limit,
        team.rpm_limit,
        team.team_member_permissions.as_deref(),
        team.access_group_ids.as_deref()
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn lock_team(executor: impl PgExecutor<'_>, team_id: &str) -> Result<(), Error> {
    sqlx::query_file_scalar!("src/team/queries/lock_team.sql", team_id)
        .fetch_one(executor)
        .await?;
    Ok(())
}

/// The access groups `team_id` names, with its row locked, or `None` when the team is gone.
pub(super) async fn lock_team_access_group_ids(
    executor: impl PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<Vec<String>>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_team_access_group_ids.sql", team_id)
            .fetch_optional(executor)
            .await?,
    )
}

/// An access group on either side of a reconcile, and whether it lists the team now.
#[macro_rules_attribute::apply(crate::db_row)]
pub(super) struct TeamAccessGroup {
    pub access_group_id: String,
    pub attached: bool,
}

pub(super) async fn access_groups_of_team(
    executor: impl PgExecutor<'_>,
    team_id: &str,
    access_group_ids: &[String],
) -> Result<Vec<TeamAccessGroup>, Error> {
    Ok(sqlx::query_file_as!(
        TeamAccessGroup,
        "src/team/queries/access_groups_of_team.sql",
        team_id,
        access_group_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_access_groups(
    executor: impl PgExecutor<'_>,
    access_group_ids: &[String],
) -> Result<(), Error> {
    sqlx::query_file_scalar!("src/team/queries/lock_access_groups.sql", access_group_ids)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn attach_team_to_access_groups(
    executor: impl PgExecutor<'_>,
    team_id: &str,
    access_group_ids: &[String],
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/team/queries/attach_team_to_access_groups.sql",
        team_id,
        access_group_ids
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn detach_team_from_access_groups(
    executor: impl PgExecutor<'_>,
    team_id: &str,
    access_group_ids: &[String],
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/team/queries/detach_team_from_access_groups.sql",
        team_id,
        access_group_ids
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn record_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/record_by_team_id.sql", team_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn count_records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/count_records.sql")
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn records_by_team_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    team_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/records_by_team_id_in.sql", team_id_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/team/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn records_by_organization_id_in_with_model(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/records_by_organization_id_in_with_model.sql",
        organization_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_with_model(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/records_with_model.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_team_alias_asc_take_skip(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/records_by_team_alias_asc_take_skip.sql",
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_team_id_with_model_and_object_permission_and_organization(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/record_by_team_id_with_model_and_object_permission_and_organization.sql",
        team_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/first_record_by_team_id.sql", team_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_team_id_in_with_model(
    executor: impl sqlx::PgExecutor<'_>,
    team_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/records_by_team_id_in_with_model.sql",
        team_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc_take(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/records_by_created_at_desc_take.sql", take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_team_id_with_model(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/record_by_team_id_with_model.sql", team_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_take(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/records_take.sql", take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_team_alias(
    executor: impl sqlx::PgExecutor<'_>,
    team_alias: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/records_by_team_alias.sql", team_alias)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_organization_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/records_by_organization_id_in.sql",
        organization_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn update_models_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    models: &[String],
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_models_by_team_id.sql",
        team_id,
        models
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/delete_by_team_id.sql", team_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn update_members_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    members: &[String],
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_members_by_team_id.sql",
        team_id,
        members
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_metadata_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    metadata: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_metadata_by_team_id.sql",
        team_id,
        sqlx::types::Json(metadata) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_updated_at_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_updated_at_by_team_id.sql",
        team_id,
        updated_at
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_models_by_team_id_with_model_object_permission(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    models: &[String],
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_models_by_team_id_with_model_object_permission.sql",
        team_id,
        models
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_team_member_permissions_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    team_member_permissions: &[String],
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_team_member_permissions_by_team_id.sql",
        team_id,
        team_member_permissions
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_rows_object_permission_id_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    object_permission_id: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/team/queries/update_rows_object_permission_id_by_team_id.sql",
        team_id,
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
        sqlx::query_file_scalar!("src/team/queries/app_resource_page.sql", skip, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn teams_with_member(
    executor: impl sqlx::PgExecutor<'_>,
    member_filter: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/teams_with_member.sql", member_filter)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn append_models(
    executor: impl sqlx::PgExecutor<'_>,
    models: &[String],
    team_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/team/queries/append_models.sql", models, team_id)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn scim_teams(
    executor: impl sqlx::PgExecutor<'_>,
    team_alias: Option<&str>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/scim_teams.sql", team_alias, take, skip)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn count_scim_teams(
    executor: impl sqlx::PgExecutor<'_>,
    team_alias: Option<&str>,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/count_scim_teams.sql", team_alias)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn teams_listing_model(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/teams_listing_model.sql", model_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_team_allowlist(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_team_allowlist.sql", team_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_team_allowlists(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_team_allowlists.sql", model_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_for_agent_grant(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_for_agent_grant.sql", team_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn link_agent_grant(
    executor: impl sqlx::PgExecutor<'_>,
    permission_id: &str,
    team_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/team/queries/link_agent_grant.sql",
        permission_id,
        team_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/team/queries/increment_spend.sql", team_id, cost)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn lock_organization_teams(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/lock_organization_teams.sql",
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
        "src/team/queries/delete_for_organization.sql",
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
    Ok(
        sqlx::query_file_scalar!("src/team/queries/window_limits_page.sql", cursor, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn current_window_limits(
    executor: impl sqlx::PgExecutor<'_>,
    row_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/current_window_limits.sql", row_id)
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
        "src/team/queries/compare_window_limits.sql",
        row_id,
        expected_json,
        updated_json
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn reset_spend_page(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/team/queries/reset_spend_page.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn global_reset_teams(
    executor: impl sqlx::PgExecutor<'_>,
    after: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/global_reset_teams.sql", after, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_teams_for_global_reset(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/team/queries/lock_teams_for_global_reset.sql")
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn reset_all_team_spend(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/team/queries/reset_all_team_spend.sql")
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn record_by_linked_model(
    executor: impl sqlx::PgExecutor<'_>,
    model_id: i32,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/record_by_linked_model.sql", model_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn append_member(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/append_member.sql", team_id, user_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn lock_teams_for_delete(
    executor: impl sqlx::PgExecutor<'_>,
    teams: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_teams_for_delete.sql", teams)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn remove_selected_teams(
    executor: impl sqlx::PgExecutor<'_>,
    teams: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/team/queries/remove_selected_teams.sql", teams)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn due_for_reset(
    executor: impl sqlx::PgExecutor<'_>,
    reset_at: chrono::DateTime<chrono::Utc>,
    take: Option<i32>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/due_for_reset.sql", reset_at, take)
            .persistent(false)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_team_if_new(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/insert_team_if_new.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_team(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/upsert_team.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn check_group_membership(
    executor: impl sqlx::PgExecutor<'_>,
    group_id: &str,
    stored: &[String],
    requested: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/check_group_membership.sql",
        group_id,
        stored,
        requested
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn assigned_teams(
    executor: impl sqlx::PgExecutor<'_>,
    team_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/assigned_teams.sql", team_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_assigned_teams(
    executor: impl sqlx::PgExecutor<'_>,
    team_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_assigned_teams.sql", team_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn teams_for_groups(
    executor: impl sqlx::PgExecutor<'_>,
    group_ids: &[String],
    team_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/teams_for_groups.sql", group_ids, team_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn replace_team_groups(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/replace_team_groups.sql",
        team_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn model_alias_warnings(
    executor: impl sqlx::PgExecutor<'_>,
    aliases: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/model_alias_warnings.sql", aliases, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn callback_metadata(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/callback_metadata.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn count_roster(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    filters: &serde_json::value::RawValue,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/count_roster.sql",
        team_id,
        sqlx::types::Json(filters) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn roster_page(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::RosterPageParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::RosterPageParams {
        team_id,
        filters,
        ordering,
        take,
        skip,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/roster_page.sql",
        team_id,
        sqlx::types::Json(filters) as _,
        ordering,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn admin_teams_and_keys(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/admin_teams_and_keys.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn team_aliases(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/team_aliases.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn count_listed_teams(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/count_listed_teams.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn listed_teams(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
    ordering: &[String],
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/listed_teams.sql",
        sqlx::types::Json(criteria) as _,
        ordering,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_suggestions(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
    ordering: &[String],
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/team_suggestions.sql",
        sqlx::types::Json(criteria) as _,
        ordering,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn sorted_team_ids(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
    sort_key: &str,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/sorted_team_ids.sql",
        sqlx::types::Json(criteria) as _,
        sort_key,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn patch_scim_team(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/patch_scim_team.sql",
        team_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn permission_page(
    executor: impl sqlx::PgExecutor<'_>,
    cursor: Option<&str>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/permission_page.sql", cursor, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn set_member_permissions(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/team/queries/set_member_permissions.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn set_blocked(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/set_blocked.sql",
        team_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_rows_by_team_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    team_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/team/queries/delete_rows_by_team_id_in.sql", team_ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn replace_roster(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    members: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/replace_roster.sql", team_id, members)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn roster_under_advisory_lock(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/roster_under_advisory_lock.sql", team_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn organization_allocations(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/organization_allocations.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_org_team_allocation(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/lock_org_team_allocation.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn current_org_allocations(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/current_org_allocations.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn create_team(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/create_team.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn lock_team_access_groups(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_team_access_groups.sql", team_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn other_team_allocations(
    executor: impl sqlx::PgExecutor<'_>,
    field: &str,
    owner_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/other_team_allocations.sql",
        field,
        owner_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn update_team_settings(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    changes: &serde_json::value::RawValue,
    guard_budget: bool,
    expected_budget: Option<f64>,
    expected_organization: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_team_settings.sql",
        team_id,
        sqlx::types::Json(changes) as _,
        guard_budget,
        expected_budget,
        expected_organization
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn lock_team_window_settings(
    executor: impl sqlx::PgExecutor<'_>,
    row_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/lock_team_window_settings.sql", row_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn update_team(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/update_team.sql",
        team_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn create_team_record(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/team/queries/create_team_record.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn remove_member(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/team/queries/remove_member.sql", team_id, user_id)
            .fetch_optional(executor)
            .await?,
    )
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use super::{find_organization_team_rosters, find_team, find_teams_by_alias};
    use crate::Inserted;
    use crate::team::repository::{NewTeam, insert_once};
    use crate::test_support::{OneTransaction, database_pool, insert_budget, leave_utc};
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    #[rstest]
    #[case::with_model_aliases(Some(r#"{"gpt": "gpt-4o"}"#))]
    #[case::without_model_aliases(None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_team_with_its_model_aliases(
        #[case] aliases: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture writes are outside the compile-checked query set"
        )]
        let model_id: Option<i32> = sqlx::query_scalar(
            r#"INSERT INTO "LiteLLM_ModelTable" (aliases, created_by, updated_by)
               SELECT $1::jsonb, 'a', 'b' WHERE $1 IS NOT NULL RETURNING id"#,
        )
        .bind(aliases)
        .fetch_optional(&mut *tx)
        .await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture writes are outside the compile-checked query set"
        )]
        let _inserted = sqlx::query(
            r#"INSERT INTO "LiteLLM_TeamTable"
                   (team_id, team_alias, models, members_with_roles, metadata, tpm_limit,
                    budget_reset_at, created_at, updated_at, model_id, admins)
               VALUES ('find-team', 'alias', '{gpt-4o}', '[{"role": "admin", "user_id": "u"}]',
                       '{"k": 1}', 9007199254740993, '2026-01-02 03:04:05.678',
                       '2026-01-01', '2026-01-01', $1, NULL)"#,
        )
        .bind(model_id)
        .execute(&mut *tx)
        .await?;

        let team = find_team(&mut *tx, "find-team")
            .await?
            .ok_or("team missing")?;

        assert_eq!(team.team_alias.as_deref(), Some("alias"));
        assert_eq!(team.models, ["gpt-4o"]);
        assert!(team.admins.is_empty());
        assert_eq!(team.tpm_limit, Some(9_007_199_254_740_993));
        assert_eq!(
            team.members_with_roles.get(),
            r#"[{"role": "admin", "user_id": "u"}]"#
        );
        assert_eq!(team.model_id, model_id);
        let encoded = serde_json::to_value(&team)?;
        assert_eq!(encoded["budget_reset_at"], "2026-01-02T03:04:05.678+00:00");
        assert_eq!(encoded["created_at"], "2026-01-01T00:00:00+00:00");
        assert_eq!(
            encoded["litellm_model_table"],
            model_id.map_or(serde_json::Value::Null, |id| serde_json::json!({
                "id": id, "model_aliases": {"gpt": "gpt-4o"}, "created_by": "a", "updated_by": "b"
            }))
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn missing_team_is_none(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        assert!(find_team(&pool, "no-such-team").await?.is_none());
        Ok(())
    }

    #[rstest]
    #[case::unique("unique-alias", &["by-alias-a"])]
    #[case::shared("shared-alias", &["by-alias-b", "by-alias-c"])]
    #[case::missing("no-such-alias", &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_teams_by_alias(
        #[case] alias: &str,
        #[case] expected: &[&str],
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture writes are outside the compile-checked query set"
        )]
        let _inserted = sqlx::query(
            r#"INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, created_at, updated_at)
               VALUES ('by-alias-a', 'unique-alias', '2026-01-01', '2026-01-01'),
                      ('by-alias-b', 'shared-alias', '2026-01-01', '2026-01-01'),
                      ('by-alias-c', 'shared-alias', '2026-01-01', '2026-01-01'),
                      ('by-alias-d', 'shared-alias', '2026-01-01', '2026-01-01')"#,
        )
        .execute(&mut *tx)
        .await?;

        let teams = find_teams_by_alias(&mut *tx, alias).await?;

        assert_eq!(
            teams
                .iter()
                .map(|team| team.team_id.as_str())
                .collect::<Vec<_>>(),
            expected
        );
        Ok(())
    }

    #[rstest]
    #[case::with_teams("roster-org", &[("roster-a", r#"[{"role": "admin", "user_id": "ü"}]"#), ("roster-b", "{}")])]
    #[case::without_teams("no-such-org", &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_the_rosters_of_an_organizations_teams(
        #[case] organization_id: &str,
        #[case] expected: &[(&str, &str)],
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_budget(&mut tx, "roster-budget").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture writes are outside the compile-checked query set"
        )]
        let _organization = sqlx::query(
            r#"INSERT INTO "LiteLLM_OrganizationTable"
                   (organization_id, organization_alias, budget_id, models, created_by, updated_by)
               VALUES ('roster-org', 'org', 'roster-budget', '{}', 'a', 'a')"#,
        )
        .execute(&mut *tx)
        .await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture writes are outside the compile-checked query set"
        )]
        let _teams = sqlx::query(
            r#"INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id, members_with_roles, updated_at)
               VALUES ('roster-a', 'roster-org', '[{"role": "admin", "user_id": "ü"}]', now()),
                      ('roster-b', 'roster-org', DEFAULT, now()),
                      ('roster-c', NULL, '[{"role": "user", "user_id": "u"}]', now())"#,
        )
        .execute(&mut *tx)
        .await?;

        let mut rosters = find_organization_team_rosters(&mut *tx, organization_id).await?;
        rosters.sort_by(|left, right| left.team_id.cmp(&right.team_id));

        assert_eq!(
            rosters
                .iter()
                .map(|team| (team.team_id.as_str(), team.members_with_roles.get()))
                .collect::<Vec<_>>(),
            expected
        );
        Ok(())
    }

    /// The rows `_get_team_db_check(team_id, prisma_client, team_id_upsert=True)` stored on 2026-11-27 against a
    /// migrated Postgres, once for `py-bare` and once for `py-defaults` with `default_team_params` setting the
    /// organization, the budget and its duration, the limits, the member permissions and the access groups, as
    /// `row_to_json` reads them less their two times, and the access groups after the second
    const PYTHON_BARE_TEAM: &str = concat!(
        r#"{"access_group_ids":[],"admins":[],"allow_team_guardrail_config":false,"blocked":false,"budget_d"#,
        r#"uration":null,"budget_limits":null,"budget_reset_at":null,"default_team_member_models":[],"max_b"#,
        r#"udget":null,"max_parallel_requests":null,"members":[],"members_with_roles":[],"metadata":{},"mod"#,
        r#"el_id":null,"model_max_budget":{},"model_spend":{},"models":[],"object_permission_id":null,"orga"#,
        r#"nization_id":null,"policies":[],"router_settings":{},"rpm_limit":null,"soft_budget":null,"spend""#,
        r#":0,"team_alias":null,"team_id":"py-bare","team_member_permissions":[],"tpd_limit":null,"tpm_limi"#,
        r#"t":null}"#,
    );
    const PYTHON_DEFAULTS_TEAM: &str = concat!(
        r#"{"access_group_ids":["wanted"],"admins":[],"allow_team_guardrail_config":false,"blocked":false,""#,
        r#"budget_duration":"30d","budget_limits":null,"budget_reset_at":"2026-12-01T00:00:00","default_tea"#,
        r#"m_member_models":[],"max_budget":10,"max_parallel_requests":null,"members":[],"members_with_role"#,
        r#"s":[],"metadata":{},"model_id":null,"model_max_budget":{},"model_spend":{},"models":[],"object_p"#,
        r#"ermission_id":null,"organization_id":"org","policies":[],"router_settings":{},"rpm_limit":10,"so"#,
        r#"ft_budget":null,"spend":0,"team_alias":null,"team_id":"py-defaults","team_member_permissions":[""#,
        r#"/key/generate"],"tpd_limit":null,"tpm_limit":100}"#,
    );
    const PYTHON_ACCESS_GROUPS: &str =
        r#"[["stale", []], ["unrelated", ["other"]], ["wanted", ["py-defaults"]]]"#;

    /// The organization `py-defaults` names, and access groups on either side of its reconcile: `wanted` lists no
    /// team, `stale` lists `py-defaults` already, as a deleted team of the same id leaves it, and `unrelated` lists
    /// another team
    async fn insert_team_neighbours(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        insert_budget(tx, "org-budget").await?;
        let statements = [
            r#"INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, created_by, updated_by)
               VALUES ('org', 'Org', 'org-budget', 'test', 'test')"#,
            r#"INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, assigned_team_ids)
               VALUES ('wanted', 'Wanted', ARRAY[]::text[]), ('stale', 'Stale', ARRAY['py-defaults']),
                      ('unrelated', 'Unrelated', ARRAY['other'])"#,
        ];
        for statement in statements {
            #[expect(
                clippy::disallowed_methods,
                reason = "Fixture inserts are outside the compile-checked query set"
            )]
            sqlx::query(statement).execute(&mut **tx).await?;
        }
        Ok(())
    }

    /// The stored row of `team_id` as `row_to_json` reads it, less its two times, and whether both are UTC now
    async fn stored_team(
        tx: &mut Transaction<'_, Postgres>,
        team_id: &str,
    ) -> Result<(serde_json::Value, bool), Box<dyn StdError>> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        let (row, stamped_now): (serde_json::Value, bool) = sqlx::query_as(
            r#"SELECT to_jsonb(t) - 'created_at' - 'updated_at',
                      abs(extract(epoch FROM t.created_at - (now() AT TIME ZONE 'UTC'))) < 1
                      AND abs(extract(epoch FROM t.updated_at - (now() AT TIME ZONE 'UTC'))) < 1
               FROM "LiteLLM_TeamTable" AS t WHERE t.team_id = $1"#,
        )
        .bind(team_id)
        .fetch_one(&mut **tx)
        .await?;
        Ok((row, stamped_now))
    }

    async fn access_groups(
        tx: &mut Transaction<'_, Postgres>,
    ) -> Result<serde_json::Value, sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        let read = sqlx::query_scalar(
            r#"SELECT jsonb_agg(jsonb_build_array(access_group_id, assigned_team_ids) ORDER BY access_group_id)
               FROM "LiteLLM_AccessGroupTable""#,
        );
        read.fetch_one(&mut **tx).await
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn team_insert_by_id_alone_stores_the_row_python_stores_stamped_in_utc(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;

        let inserted = insert_once(
            &mut OneTransaction(&mut tx),
            &NewTeam {
                team_id: "py-bare".to_owned(),
                ..NewTeam::default()
            },
        )
        .await?;

        assert_eq!(
            (
                matches!(&inserted.team, Inserted::Created(team) if team.team_id == "py-bare"),
                inserted.access_groups,
                stored_team(&mut tx, "py-bare").await?,
            ),
            (
                true,
                Vec::<String>::new(),
                (serde_json::from_str(PYTHON_BARE_TEAM)?, true)
            )
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn team_insert_with_defaults_stores_the_row_python_stores_and_reconciles_its_access_groups(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_team_neighbours(&mut tx).await?;

        let inserted = insert_once(
            &mut OneTransaction(&mut tx),
            &NewTeam {
                team_id: "py-defaults".to_owned(),
                organization_id: Some("org".to_owned()),
                max_budget: Some(10.0),
                budget_duration: Some("30d".to_owned()),
                budget_reset_at: Some("2026-12-01T00:00:00Z".parse()?),
                tpm_limit: Some(100),
                rpm_limit: Some(10),
                team_member_permissions: Some(vec!["/key/generate".to_owned()]),
                access_group_ids: Some(vec!["wanted".to_owned()]),
            },
        )
        .await?;

        assert_eq!(
            (
                inserted.access_groups,
                stored_team(&mut tx, "py-defaults").await?.0,
                access_groups(&mut tx).await?,
            ),
            (
                vec!["stale".to_owned(), "wanted".to_owned()],
                serde_json::from_str::<serde_json::Value>(PYTHON_DEFAULTS_TEAM)?,
                serde_json::from_str::<serde_json::Value>(PYTHON_ACCESS_GROUPS)?,
            )
        );
        Ok(())
    }

    /// A team id stored first gets that team back, and nothing else is written: not the defaults, not the access
    /// groups
    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn team_insert_that_loses_to_a_stored_team_returns_it_and_writes_nothing(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_team_neighbours(&mut tx).await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(
            r#"INSERT INTO "LiteLLM_TeamTable" (team_id, max_budget, created_at, updated_at)
               VALUES ('py-defaults', 1.0, '2026-11-01 00:00:00', '2026-11-01 00:00:00')"#,
        )
        .execute(&mut *tx)
        .await?;

        let inserted = insert_once(
            &mut OneTransaction(&mut tx),
            &NewTeam {
                team_id: "py-defaults".to_owned(),
                max_budget: Some(10.0),
                access_group_ids: Some(vec!["wanted".to_owned()]),
                ..NewTeam::default()
            },
        )
        .await?;

        assert_eq!(
            (
                match inserted.team {
                    Inserted::Conflict(Some(team)) => team.max_budget,
                    _ => None,
                },
                inserted.access_groups,
                access_groups(&mut tx).await?,
            ),
            (
                Some(1.0),
                Vec::<String>::new(),
                serde_json::json!([
                    ["stale", ["py-defaults"]],
                    ["unrelated", ["other"]],
                    ["wanted", []]
                ]),
            )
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
    async fn team_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let before = super::count_records(&mut *tx).await?;
        let id = seed_record(
            &mut tx,
            r#"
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
                model_row AS (
                    INSERT INTO "LiteLLM_ModelTable" ("created_by", "updated_by")
                    VALUES ($1::text, $1::text)
                    RETURNING "id"
                ),
                team_row AS (
                    INSERT INTO "LiteLLM_TeamTable" (
                            "team_id", "team_alias", "organization_id", "object_permission_id",
                            "members_with_roles", "model_id"
                        )
                    VALUES (
                            $1::text, $1::text, $1::text, $1::text,
                            '{"text":"A, 한","values":[null,2]}'::jsonb, (SELECT id FROM model_row)
                        )
                    RETURNING "team_id"
                )
                SELECT "team_id"::text FROM team_row
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::record_by_team_id(&mut *tx, &key).await?,
            "team_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["members_with_roles"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_team_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        assert_eq!(super::count_records(&mut *tx).await?, before + 1);
        projected_record(
            super::records_by_team_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "team_id",
            &id,
        )?;
        assert!(
            super::records_by_team_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(super::records(&mut *tx).await?, "team_id", &id)?;
        let row = projected_record(
            super::records_by_organization_id_in_with_model(&mut *tx, std::slice::from_ref(&key))
                .await?,
            "team_id",
            &id,
        )?;
        assert!(row["litellm_model_table"]["id"].is_number());
        assert!(
            super::records_by_organization_id_in_with_model(&mut *tx, &[])
                .await?
                .is_empty()
        );
        let row = projected_record(super::records_with_model(&mut *tx).await?, "team_id", &id)?;
        assert!(row["litellm_model_table"]["id"].is_number());
        projected_record(
            super::records_by_team_alias_asc_take_skip(&mut *tx, 100000, 0).await?,
            "team_id",
            &id,
        )?;
        let row = projected_record(
            super::record_by_team_id_with_model_and_object_permission_and_organization(
                &mut *tx, &key,
            )
            .await?,
            "team_id",
            &id,
        )?;
        assert!(row["litellm_model_table"]["id"].is_number());
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        assert_eq!(row["litellm_organization_table"]["organization_id"], key);
        assert!(
            super::record_by_team_id_with_model_and_object_permission_and_organization(
                &mut *tx, "missing"
            )
            .await?
            .is_none()
        );
        projected_record(
            super::first_record_by_team_id(&mut *tx, &key).await?,
            "team_id",
            &id,
        )?;
        let row = projected_record(
            super::records_by_team_id_in_with_model(&mut *tx, std::slice::from_ref(&key)).await?,
            "team_id",
            &id,
        )?;
        assert!(row["litellm_model_table"]["id"].is_number());
        projected_record(
            super::records_by_created_at_desc_take(&mut *tx, 100000).await?,
            "team_id",
            &id,
        )?;
        let row = projected_record(
            super::record_by_team_id_with_model(&mut *tx, &key).await?,
            "team_id",
            &id,
        )?;
        assert!(row["litellm_model_table"]["id"].is_number());
        assert!(
            super::record_by_team_id_with_model(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(super::records_take(&mut *tx, 100000).await?, "team_id", &id)?;
        projected_record(
            super::records_by_team_alias(&mut *tx, &key).await?,
            "team_id",
            &id,
        )?;
        assert!(
            super::records_by_team_alias(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_organization_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "team_id",
            &id,
        )?;
        Ok(())
    }
}
