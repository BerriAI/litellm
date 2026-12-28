//! `LiteLLM_UserTable` reads and the conditional writes the user repository makes while resolving a sign-in

use serde::{Deserialize, Serialize};
use sqlx::{
    PgExecutor,
    types::{Json, chrono::NaiveDateTime},
};

use litellm_db::Error;

use super::repository::NewUserDefaults;
use crate::{RawJson, utc_timestamp};

/// One `LiteLLM_UserTable` row without its password hash, with its organization memberships
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct User {
    pub user_id: String,
    pub user_alias: Option<String>,
    pub team_id: Option<String>,
    pub sso_user_id: Option<String>,
    pub organization_id: Option<String>,
    pub object_permission_id: Option<String>,
    pub password_reset_required: Option<bool>,
    #[serde(with = "utc_timestamp::option")]
    pub last_breach_check_at: Option<NaiveDateTime>,
    pub teams: Vec<String>,
    pub user_role: Option<String>,
    pub max_budget: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollover_max_budget: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollover_credit: Option<f64>,
    pub budget_limits: Option<RawJson>,
    pub spend: f64,
    pub user_email: Option<String>,
    pub models: Vec<String>,
    pub metadata: RawJson,
    pub max_parallel_requests: Option<i32>,
    pub tpm_limit: Option<i64>,
    pub rpm_limit: Option<i64>,
    pub budget_duration: Option<String>,
    #[serde(with = "utc_timestamp::option")]
    pub budget_reset_at: Option<NaiveDateTime>,
    pub allowed_cache_controls: Vec<String>,
    pub policies: Vec<String>,
    pub model_spend: RawJson,
    pub model_max_budget: RawJson,
    #[serde(with = "utc_timestamp::option")]
    pub created_at: Option<NaiveDateTime>,
    #[serde(with = "utc_timestamp::option")]
    pub updated_at: Option<NaiveDateTime>,
    pub organization_memberships: Json<Vec<OrganizationMembership>>,
}

impl User {
    /// The `spend` column, what a budget counter for this row is seeded and floored from.
    pub fn spend(&self) -> f64 {
        self.spend
    }
}

/// One `LiteLLM_OrganizationMembership` row, as a user row includes it
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Deserialize, Serialize)]
pub struct OrganizationMembership {
    pub user_id: String,
    pub organization_id: String,
    pub user_role: Option<String>,
    pub spend: Option<f64>,
    pub budget_id: Option<String>,
    #[serde(serialize_with = "utc_timestamp::option::serialize")]
    pub created_at: Option<NaiveDateTime>,
    #[serde(serialize_with = "utc_timestamp::option::serialize")]
    pub updated_at: Option<NaiveDateTime>,
}

/// Whether a user opted out of Lens, and whether an admin excluded them from it.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Copy, Eq, Serialize)]
pub struct LensPrivacy {
    pub opted_out: bool,
    pub excluded: bool,
}

/// The user whose id is `user_id`, else the one whose SSO id is `sso_user_id`
pub(super) async fn find_user(
    executor: impl PgExecutor<'_>,
    user_id: Option<&str>,
    sso_user_id: Option<&str>,
) -> Result<Option<User>, Error> {
    Ok(
        sqlx::query_file_as!(User, "src/user/queries/find_user.sql", user_id, sso_user_id)
            .fetch_optional(executor)
            .await?,
    )
}

/// A user whose email matches `user_email` ignoring case, the lowest id first; with `unlinked_only`, only one no
/// sign-in has linked yet
pub(super) async fn find_user_by_email(
    executor: impl PgExecutor<'_>,
    user_email: &str,
    unlinked_only: bool,
) -> Result<Option<User>, Error> {
    Ok(sqlx::query_file_as!(
        User,
        "src/user/queries/find_user_by_email.sql",
        user_email,
        unlinked_only
    )
    .fetch_optional(executor)
    .await?)
}

/// Whether a user other than `user_id` holds `user_email`, ignoring case
pub(super) async fn email_belongs_to_another_user(
    executor: impl PgExecutor<'_>,
    user_email: &str,
    user_id: &str,
) -> Result<bool, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/email_belongs_to_another_user.sql",
        user_email,
        user_id
    )
    .fetch_one(executor)
    .await?)
}

/// Links `sso_user_id` to `user_id` only while the row has none; false when it already had one, the row is
/// missing, or another row holds that sign-in id
pub(super) async fn link_null_sso_user_id(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    sso_user_id: &str,
) -> Result<bool, Error> {
    let result = sqlx::query_file!(
        "src/user/queries/link_null_sso_user_id.sql",
        user_id,
        sso_user_id
    )
    .execute(executor)
    .await;
    match result {
        Ok(done) => Ok(done.rows_affected() == 1),
        Err(sqlx::Error::Database(error)) if error.is_unique_violation() => Ok(false),
        Err(error) => Err(error.into()),
    }
}

pub(super) async fn set_sso_user_id(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    sso_user_id: &str,
) -> Result<(), Error> {
    sqlx::query_file!("src/user/queries/set_sso_user_id.sql", user_id, sso_user_id)
        .execute(executor)
        .await?;
    Ok(())
}

/// Sets `user_email` on `user_id` while it has none, unless another user holds it and `links_any_user` is off.
/// The email now stored, or `None` when another user holds it or the row is gone
pub(super) async fn backfill_user_email(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    user_email: &str,
    links_any_user: bool,
) -> Result<Option<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/backfill_user_email.sql",
        user_id,
        user_email,
        links_any_user
    )
    .fetch_optional(executor)
    .await?)
}

/// Sets `user_email` on `user_id` while it has none, unless another user holds it and `links_any_user` is off; the
/// row as stored, stamped in UTC, or `None` when this statement filled nothing
pub(super) async fn fill_missing_user_email(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    user_email: &str,
    links_any_user: bool,
) -> Result<Option<User>, Error> {
    Ok(sqlx::query_file_as!(
        User,
        "src/user/queries/fill_missing_user_email.sql",
        user_id,
        user_email,
        links_any_user
    )
    .fetch_optional(executor)
    .await?)
}

/// The row of `user_id` when it holds an email and no other user holds `user_email` or `links_any_user` is on
pub(super) async fn find_user_with_stored_email(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    user_email: &str,
    links_any_user: bool,
) -> Result<Option<User>, Error> {
    Ok(sqlx::query_file_as!(
        User,
        "src/user/queries/find_user_with_stored_email.sql",
        user_id,
        user_email,
        links_any_user
    )
    .fetch_optional(executor)
    .await?)
}

/// A user to create. `email_may_be_shared` stores the email even when another user holds it
pub(super) struct NewUser<'a> {
    pub user_id: &'a str,
    pub user_email: Option<&'a str>,
    pub email_may_be_shared: bool,
    pub sso_user_id: Option<&'a str>,
    pub defaults: &'a NewUserDefaults,
}

/// Sets the role of `user_id`; the row as stored, or `None` when no row has that id
pub(super) async fn set_user_role(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    user_role: &str,
) -> Result<Option<User>, Error> {
    Ok(sqlx::query_file_as!(
        User,
        "src/user/queries/set_user_role.sql",
        user_id,
        user_role
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn deactivate(
    executor: impl PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<RawJson>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/deactivate.sql", user_id)
            .fetch_optional(executor)
            .await?,
    )
}

/// The Lens privacy settings of `user_id`, or `None` when no row has that id.
pub(super) async fn find_lens_privacy(
    executor: impl PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<LensPrivacy>, Error> {
    Ok(sqlx::query_file_as!(
        LensPrivacy,
        "src/user/queries/find_lens_privacy.sql",
        user_id
    )
    .fetch_optional(executor)
    .await?)
}

/// Sets the Lens privacy settings of `user_id` that are given and keeps the others; both as stored, or `None` when
/// no row has that id.
pub(super) async fn set_lens_privacy(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    opted_out: Option<bool>,
    excluded: Option<bool>,
) -> Result<Option<LensPrivacy>, Error> {
    Ok(sqlx::query_file_as!(
        LensPrivacy,
        "src/user/queries/set_lens_privacy.sql",
        user_id,
        opted_out,
        excluded
    )
    .fetch_optional(executor)
    .await?)
}

/// The first `limit` users an admin excluded from Lens whose id comes after `cursor`, in id order.
pub(super) async fn find_lens_exclusions(
    executor: impl PgExecutor<'_>,
    cursor: Option<&str>,
    limit: i64,
) -> Result<Vec<String>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/find_lens_exclusions.sql", cursor, limit)
            .fetch_all(executor)
            .await?,
    )
}

/// Those of `user_ids` who opted out of Lens or were excluded from it, in no particular order.
pub(super) async fn find_blocked_lens_owners(
    executor: impl PgExecutor<'_>,
    user_ids: &[String],
) -> Result<Vec<String>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/find_blocked_lens_owners.sql", user_ids)
            .fetch_all(executor)
            .await?,
    )
}

/// Inserts `new_user`; the row as stored, or `None` when its id or SSO id is already taken
pub(super) async fn insert_user(
    executor: impl PgExecutor<'_>,
    new_user: &NewUser<'_>,
) -> Result<Option<User>, Error> {
    let defaults = new_user.defaults;
    Ok(sqlx::query_file_as!(
        User,
        "src/user/queries/insert_user.sql",
        new_user.user_id,
        new_user.user_email,
        new_user.email_may_be_shared,
        new_user.sso_user_id,
        defaults.user_role.as_deref(),
        defaults.max_budget,
        defaults.budget_duration.as_deref(),
        defaults.budget_reset_at.and_then(utc_timestamp::naive_utc),
        defaults.models.as_deref(),
        defaults.budget_limits.as_ref(),
        defaults.tpm_limit,
        defaults.rpm_limit,
        defaults.max_parallel_requests,
        defaults.user_alias.as_deref(),
        defaults.team_id.as_deref(),
        defaults.organization_id.as_deref(),
        defaults.object_permission_id.as_deref(),
        defaults.password_reset_required,
        defaults.metadata.as_ref(),
        defaults.allowed_cache_controls.as_deref(),
        defaults.policies.as_deref(),
        defaults.model_max_budget.as_ref()
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/record_by_user_id.sql", user_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_by_user_id_with_organization_memberships(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/record_by_user_id_with_organization_memberships.sql",
        user_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/count_records.sql")
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn records_by_created_at_desc_take_skip(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/records_by_created_at_desc_take_skip.sql",
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_user_id_in.sql", user_id_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_user_id_with_object_permission(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/record_by_user_id_with_object_permission.sql",
        user_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/first_record_by_user_id.sql", user_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn first_record_by_user_email(
    executor: impl sqlx::PgExecutor<'_>,
    user_email: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/first_record_by_user_email.sql",
        user_email
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_created_at_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_password_set(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_password_set.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_user_id_in_and_user_email(
    executor: impl sqlx::PgExecutor<'_>,
    user_id_in: &[String],
    user_email: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/records_by_user_id_in_and_user_email.sql",
        user_id_in,
        user_email
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn update_password_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    password: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/update_password_by_user_id.sql",
        user_id,
        password
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_rows_metadata_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    metadata: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/update_rows_metadata_by_user_id.sql",
        user_id,
        sqlx::types::Json(metadata) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_user_role_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    user_role: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/update_user_role_by_user_id.sql",
        user_id,
        user_role
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_rows_budget_reset_at_and_spend_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    budget_reset_at: Option<chrono::DateTime<chrono::Utc>>,
    spend: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/update_rows_budget_reset_at_and_spend_by_user_id.sql",
        user_id,
        budget_reset_at,
        spend
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn chat_user(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/chat_user.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn gateway_user_page(
    executor: impl sqlx::PgExecutor<'_>,
    cursor: Option<&str>,
    page_size: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/gateway_user_page.sql", cursor, page_size)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn scim_users(
    executor: impl sqlx::PgExecutor<'_>,
    field: Option<&str>,
    value: Option<&str>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/scim_users.sql", field, value, take, skip)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn count_scim_users(
    executor: impl sqlx::PgExecutor<'_>,
    field: Option<&str>,
    value: Option<&str>,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/count_scim_users.sql", field, value)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn insert_inviter(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/insert_inviter.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn lock_user_allowlists(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/lock_user_allowlists.sql", model_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/user/queries/increment_spend.sql", user_id, cost)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn records_by_email_insensitive(
    executor: impl sqlx::PgExecutor<'_>,
    email: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_email_insensitive.sql", email)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn window_limits_page(
    executor: impl sqlx::PgExecutor<'_>,
    cursor: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/window_limits_page.sql", cursor, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn current_window_limits(
    executor: impl sqlx::PgExecutor<'_>,
    row_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/current_window_limits.sql", row_id)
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
        "src/user/queries/compare_window_limits.sql",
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
        "src/user/queries/reset_spend_page.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_artifact_owner(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/lock_artifact_owner.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn invitable_users(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
    within_own_orgs: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/invitable_users.sql",
        user_ids,
        within_own_orgs
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn match_invitee(
    executor: impl sqlx::PgExecutor<'_>,
    search: &str,
    within_own_orgs: Option<&str>,
    exclude_user: &str,
    take: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/match_invitee.sql",
        search,
        within_own_orgs,
        exclude_user,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn suggest_invitees(
    executor: impl sqlx::PgExecutor<'_>,
    search: &str,
    within_own_orgs: Option<&str>,
    exclude_user: &str,
    take: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/suggest_invitees.sql",
        search,
        within_own_orgs,
        exclude_user,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn member_addresses(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/member_addresses.sql", user_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn set_onboarding_password(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    hashed: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/set_onboarding_password.sql",
        user_id,
        hashed
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn billable_users(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/billable_users.sql")
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn records_by_emails(
    executor: impl sqlx::PgExecutor<'_>,
    emails: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_emails.sql", emails)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_sso_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    sso_user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/record_by_sso_user_id.sql", sso_user_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn shadowing_placeholders(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/shadowing_placeholders.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn create_user_record(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/create_user_record.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn insert_user_if_new(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/insert_user_if_new.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn lock_free_sso_seats(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/lock_free_sso_seats.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_sso_user_id_with_organization_memberships(
    executor: impl sqlx::PgExecutor<'_>,
    sso_user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/record_by_sso_user_id_with_organization_memberships.sql",
        sso_user_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn matching_users(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/matching_users.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_email(
    executor: impl sqlx::PgExecutor<'_>,
    user_email: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_user_email.sql", user_email)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn due_for_reset(
    executor: impl sqlx::PgExecutor<'_>,
    reset_at: chrono::DateTime<chrono::Utc>,
    take: Option<i32>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/due_for_reset.sql", reset_at, take)
            .persistent(false)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn users_and_key_aliases(
    executor: impl sqlx::PgExecutor<'_>,
    take: Option<i64>,
    skip: Option<i64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/users_and_key_aliases.sql", take, skip)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn first_matching_record(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/first_matching_record.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_user(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
    operations: &std::collections::BTreeMap<String, String>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/upsert_user.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _,
        sqlx::types::Json(operations) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn login_by_email(
    executor: impl sqlx::PgExecutor<'_>,
    email: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/login_by_email.sql", email)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn note_breach_check(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/note_breach_check.sql",
        user_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn replace_password(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/replace_password.sql",
        user_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn refresh_sso_profile(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/refresh_sso_profile.sql",
        user_id,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn refresh_if_subject_matches(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
    subject: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/refresh_if_subject_matches.sql",
        user_id,
        sqlx::types::Json(changes) as _,
        subject
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn records_by_sso_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    identities: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_sso_user_id_in.sql", identities)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn count_listed_users(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/count_listed_users.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn listed_users(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
    ordering: &[String],
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/listed_users.sql",
        sqlx::types::Json(criteria) as _,
        ordering,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn sorted_user_ids(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SortedUserIdsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::SortedUserIdsParams {
        role,
        ids,
        user_email,
        team,
        all_subjects,
        sso_ids,
        org_ids,
        search,
        take,
        skip,
        excluded_team,
        sort_key,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/sorted_user_ids.sql",
        role,
        ids,
        user_email,
        team,
        all_subjects,
        sso_ids,
        org_ids,
        search,
        take,
        skip,
        excluded_team,
        sort_key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_all_users(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/user/queries/lock_all_users.sql")
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn patch_all_users(
    executor: impl sqlx::PgExecutor<'_>,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/patch_all_users.sql",
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn patch_user_windows(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/patch_user_windows.sql",
        user_ids,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn patch_scim_user(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/patch_scim_user.sql",
        user_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn scim_identities(
    executor: impl sqlx::PgExecutor<'_>,
    ids: &[String],
    subjects: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/scim_identities.sql", ids, subjects)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn scim_member_candidates(
    executor: impl sqlx::PgExecutor<'_>,
    subject: &str,
    take: Option<i64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/scim_member_candidates.sql", subject, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_roster_users(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/user/queries/lock_roster_users.sql", user_ids)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn set_scim_roles(
    executor: impl sqlx::PgExecutor<'_>,
    role: &str,
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/user/queries/set_scim_roles.sql", role, user_ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn lock_deleted_team_members(
    executor: impl sqlx::PgExecutor<'_>,
    team_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/lock_deleted_team_members.sql", team_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn strip_deleted_teams(
    executor: impl sqlx::PgExecutor<'_>,
    team_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/user/queries/strip_deleted_teams.sql", team_ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn missing_team(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/missing_team.sql", user_ids, team_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn append_team_if_missing(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
    team_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/append_team_if_missing.sql",
        user_ids,
        team_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn detach_team(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/user/queries/detach_team.sql", team_id, user_ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn delete_rows_by_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/user/queries/delete_rows_by_user_id_in.sql", user_ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn users_by_ids_or_exact_emails(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
    emails: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/users_by_ids_or_exact_emails.sql",
        user_ids,
        emails
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn users_by_exact_emails(
    executor: impl sqlx::PgExecutor<'_>,
    emails: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/users_by_exact_emails.sql", emails)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_new_user_ids(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/user/queries/lock_new_user_ids.sql", user_ids)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn set_teams(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    teams: &[String],
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/set_teams.sql", user_id, teams)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn create_users(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user/queries/create_users.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_uncapped_user(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/update_uncapped_user.sql",
        user_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn lock_user_rollover(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/lock_user_rollover.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_user_window_settings(
    executor: impl sqlx::PgExecutor<'_>,
    row_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/lock_user_window_settings.sql", row_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_teams_has(
    executor: impl sqlx::PgExecutor<'_>,
    teams_has: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/records_by_teams_has.sql", teams_has)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/records_by_organization_id.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user/queries/delete_by_user_id.sql", user_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn update_user(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user/queries/update_user.sql",
        user_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use litellm_db::Statements;
    use sqlx::PgConnection;

    use crate::Inserted;
    use crate::Side;
    use crate::database::Connections;
    use crate::test_support::{OneTransaction, database_pool, insert_budget, leave_utc};
    use crate::user::repository::{
        NewUserDefaults, SignIn, backfill_once, insert_once, resolve_once,
    };

    #[rstest]
    #[case::increment("increment", 11.0, 11)]
    #[case::decrement("decrement", 7.0, 7)]
    #[case::multiply("multiply", 18.0, 18)]
    #[case::divide("divide", 4.5, 4)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn user_upsert_applies_arithmetic_to_the_stored_numeric_types(
        #[case] operation: &str,
        #[case] expected_float: f64,
        #[case] expected_int: i64,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let mut tx = database_pool?.begin().await?;
        let floats = [
            "spend",
            "max_budget",
            "rollover_credit",
            "rollover_max_budget",
        ];
        let integers = ["max_parallel_requests", "tpm_limit", "rpm_limit"];
        let user_id = uuid::Uuid::new_v4().to_string();
        let insert = serde_json::value::to_raw_value(&serde_json::json!({
            "user_id": user_id, "spend": 9, "max_budget": 9, "rollover_credit": 9, "rollover_max_budget": 9,
            "max_parallel_requests": 9, "tpm_limit": 9, "rpm_limit": 9,
        }))?;
        let changes = serde_json::value::to_raw_value(&serde_json::json!({
            "spend": 2, "max_budget": 2, "rollover_credit": 2, "rollover_max_budget": 2,
            "max_parallel_requests": 2, "tpm_limit": 2, "rpm_limit": 2,
        }))?;
        let operations = floats
            .into_iter()
            .chain(integers)
            .map(|field| (field.to_owned(), operation.to_owned()))
            .collect();
        super::upsert_user(&mut *tx, &insert, &changes, &operations).await?;
        let row = super::upsert_user(&mut *tx, &insert, &changes, &operations).await?;
        let value: serde_json::Value = serde_json::from_str(row.0.get())?;
        for field in floats {
            assert_eq!(value[field].as_f64(), Some(expected_float), "{field}");
        }
        for field in integers {
            assert_eq!(value[field].as_i64(), Some(expected_int), "{field}");
        }
        Ok(())
    }

    async fn insert_user(
        tx: &mut Transaction<'_, Postgres>,
        user_id: &str,
        user_email: Option<&str>,
        sso_user_id: Option<&str>,
    ) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_UserTable"
                (user_id, user_email, sso_user_id, password, models, metadata, created_at, updated_at)
            VALUES ($1, $2, $3, 'hash', ARRAY['gpt-4o'], '{"team": "a"}', '2026-11-01 00:00:00',
                    '2026-11-01 00:00:00')
            "#,
        )
        .bind(user_id)
        .bind(user_email)
        .bind(sso_user_id)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    async fn insert_membership(
        tx: &mut Transaction<'_, Postgres>,
        user_id: &str,
    ) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            WITH budget AS (
                INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by)
                VALUES ('user-repository-org-budget', 'db-query-test', 'db-query-test')
            ), organization AS (
                INSERT INTO "LiteLLM_OrganizationTable"
                    (organization_id, organization_alias, budget_id, created_by, updated_by)
                VALUES ('user-repository-org', 'org', 'user-repository-org-budget', 'db-query-test',
                        'db-query-test')
            )
            INSERT INTO "LiteLLM_OrganizationMembership"
                (user_id, organization_id, user_role, created_at, updated_at)
            VALUES ($1, 'user-repository-org', 'org_admin', '2026-11-03 00:00:00',
                    '2026-11-03 00:00:00')
            "#,
        )
        .bind(user_id)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    fn user_ids(found: Option<super::User>) -> Option<String> {
        found.map(|user| user.user_id)
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn user_by_id_carries_memberships_omits_password_and_marks_timestamps_utc(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(
            &mut tx,
            "user-repository-by-id",
            Some("a@example.com"),
            None,
        )
        .await?;
        insert_membership(&mut tx, "user-repository-by-id").await?;

        let user = super::find_user(&mut *tx, Some("user-repository-by-id"), None)
            .await?
            .ok_or("user row missing")?;

        assert_eq!(
            serde_json::to_value(user)?,
            serde_json::json!({
                "user_id": "user-repository-by-id",
                "user_alias": null,
                "team_id": null,
                "sso_user_id": null,
                "organization_id": null,
                "object_permission_id": null,
                "password_reset_required": null,
                "last_breach_check_at": null,
                "teams": [],
                "user_role": null,
                "max_budget": null,
                "budget_limits": null,
                "spend": 0.0,
                "user_email": "a@example.com",
                "models": ["gpt-4o"],
                "metadata": {"team": "a"},
                "max_parallel_requests": null,
                "tpm_limit": null,
                "rpm_limit": null,
                "budget_duration": null,
                "budget_reset_at": null,
                "allowed_cache_controls": [],
                "policies": [],
                "model_spend": {},
                "model_max_budget": {},
                "created_at": "2026-11-01T00:00:00+00:00",
                "updated_at": "2026-11-01T00:00:00+00:00",
                "organization_memberships": [{
                    "user_id": "user-repository-by-id",
                    "organization_id": "user-repository-org",
                    "user_role": "org_admin",
                    "spend": 0.0,
                    "budget_id": null,
                    "created_at": "2026-11-03T00:00:00+00:00",
                    "updated_at": "2026-11-03T00:00:00+00:00",
                }],
            })
        );
        Ok(())
    }

    #[rstest]
    #[case::id_wins_over_sso_id(
        Some("user-repository-a"),
        Some("sso-b"),
        Some("user-repository-a")
    )]
    #[case::sso_id_when_no_id_matches(
        Some("user-repository-missing"),
        Some("sso-b"),
        Some("user-repository-b")
    )]
    #[case::sso_id_alone(None, Some("sso-b"), Some("user-repository-b"))]
    #[case::neither(Some("user-repository-missing"), Some("sso-missing"), None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn user_by_id_or_sso_id(
        #[case] user_id: Option<&str>,
        #[case] sso_user_id: Option<&str>,
        #[case] expected: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-a", None, None).await?;
        insert_user(&mut tx, "user-repository-b", None, Some("sso-b")).await?;

        let found = super::find_user(&mut *tx, user_id, sso_user_id).await?;

        assert_eq!(user_ids(found).as_deref(), expected);
        Ok(())
    }

    #[rstest]
    #[case::exact("Mixed@Example.com", false, Some("user-repository-email"))]
    #[case::ignores_case("mixed@EXAMPLE.com", false, Some("user-repository-email"))]
    #[case::underscore_is_literal("mixed@example.co_", false, None)]
    #[case::percent_is_literal("mixed@example.%", false, None)]
    #[case::backslash_is_literal("mixed@example\\.com", false, None)]
    #[case::unlinked_only_skips_linked("mixed@example.com", true, None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn user_by_email(
        #[case] lookup: &str,
        #[case] unlinked_only: bool,
        #[case] expected: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(
            &mut tx,
            "user-repository-email",
            Some("Mixed@Example.com"),
            Some("sso-linked"),
        )
        .await?;

        let found = super::find_user_by_email(&mut *tx, lookup, unlinked_only).await?;

        assert_eq!(user_ids(found).as_deref(), expected);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn user_by_email_takes_the_lowest_id_of_a_shared_email(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(
            &mut tx,
            "user-repository-shared-b",
            Some("Shared@Example.com"),
            None,
        )
        .await?;
        insert_user(
            &mut tx,
            "user-repository-shared-a",
            Some("shared@example.com"),
            None,
        )
        .await?;

        let found = super::find_user_by_email(&mut *tx, "SHARED@example.com", false).await?;

        assert_eq!(user_ids(found).as_deref(), Some("user-repository-shared-a"));
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn sso_link_only_fills_an_empty_slot(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-link-a", None, None).await?;
        insert_user(&mut tx, "user-repository-link-b", None, Some("sso-held")).await?;

        let linked =
            super::link_null_sso_user_id(&mut *tx, "user-repository-link-a", "sso-new").await?;
        let relinked =
            super::link_null_sso_user_id(&mut *tx, "user-repository-link-a", "sso-other").await?;
        let found = super::find_user(&mut *tx, None, Some("sso-new")).await?;

        assert_eq!(
            (linked, relinked, user_ids(found)),
            (true, false, Some("user-repository-link-a".to_owned()))
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn sso_link_to_a_held_id_is_refused(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-held-a", None, None).await?;
        insert_user(&mut tx, "user-repository-held-b", None, Some("sso-held")).await?;

        assert!(
            !super::link_null_sso_user_id(&mut *tx, "user-repository-held-a", "sso-held").await?
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn email_ownership_ignores_case_and_the_user_itself(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(
            &mut tx,
            "user-repository-owner",
            Some("Owner@Example.com"),
            None,
        )
        .await?;

        let taken = super::email_belongs_to_another_user(
            &mut *tx,
            "owner@example.com",
            "user-repository-other",
        )
        .await?;
        let own = super::email_belongs_to_another_user(
            &mut *tx,
            "owner@example.com",
            "user-repository-owner",
        )
        .await?;

        assert_eq!((taken, own), (true, false));
        Ok(())
    }

    #[rstest]
    #[case::fills_a_null_email(
        "user-repository-null",
        "new@example.com",
        false,
        Some("new@example.com")
    )]
    #[case::keeps_a_stored_email(
        "user-repository-set",
        "new@example.com",
        false,
        Some("set@example.com")
    )]
    #[case::refuses_an_email_another_user_holds(
        "user-repository-null",
        "Owner@example.com",
        false,
        None
    )]
    #[case::returns_nothing_for_a_stored_email_another_user_holds(
        "user-repository-set",
        "owner@example.com",
        false,
        None
    )]
    #[case::links_any_user_takes_a_held_email(
        "user-repository-null",
        "owner@example.com",
        true,
        Some("owner@example.com")
    )]
    #[case::missing_row("user-repository-missing", "new@example.com", false, None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn email_backfill(
        #[case] user_id: &str,
        #[case] user_email: &str,
        #[case] links_any_user: bool,
        #[case] expected: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-null", None, None).await?;
        insert_user(
            &mut tx,
            "user-repository-set",
            Some("set@example.com"),
            None,
        )
        .await?;
        insert_user(
            &mut tx,
            "user-repository-owner",
            Some("owner@example.com"),
            None,
        )
        .await?;

        let stored =
            super::backfill_user_email(&mut *tx, user_id, user_email, links_any_user).await?;

        assert_eq!(stored.as_deref(), expected);
        Ok(())
    }

    #[rstest]
    #[case::fills_a_missing_email(
        "user-repository-null",
        "new@example.com",
        false,
        Some("new@example.com")
    )]
    #[case::keeps_a_stored_email(
        "user-repository-set",
        "new@example.com",
        false,
        Some("set@example.com")
    )]
    #[case::refuses_an_email_another_user_holds(
        "user-repository-null",
        "Owner@example.com",
        false,
        None
    )]
    #[case::returns_nothing_for_a_stored_email_another_user_holds(
        "user-repository-set",
        "owner@example.com",
        false,
        None
    )]
    #[case::links_any_user_takes_a_held_email(
        "user-repository-null",
        "owner@example.com",
        true,
        Some("owner@example.com")
    )]
    #[case::missing_row("user-repository-missing", "new@example.com", false, None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn email_backfill_returns_the_row_as_stored(
        #[case] user_id: &str,
        #[case] user_email: &str,
        #[case] links_any_user: bool,
        #[case] expected: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-null", None, None).await?;
        insert_user(
            &mut tx,
            "user-repository-set",
            Some("set@example.com"),
            None,
        )
        .await?;
        insert_user(
            &mut tx,
            "user-repository-owner",
            Some("owner@example.com"),
            None,
        )
        .await?;
        insert_membership(&mut tx, "user-repository-null").await?;

        let returned = backfill_once(
            &mut OneTransaction(&mut tx),
            user_id,
            user_email,
            links_any_user,
        )
        .await?;
        let stored = super::find_user(&mut *tx, Some(user_id), None).await?;

        assert_eq!(
            returned
                .as_ref()
                .and_then(|user| user.user_email.as_deref()),
            expected
        );
        if returned.is_some() {
            assert_eq!(returned, stored);
        }
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn email_backfill_stamps_the_row_it_fills_in_utc(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-null", None, None).await?;
        leave_utc(&mut tx).await?;

        backfill_once(
            &mut OneTransaction(&mut tx),
            "user-repository-null",
            "new@example.com",
            false,
        )
        .await?
        .ok_or("no row came back")?;

        let (_, updated_at_drift) = seconds_from_utc_now(&mut tx, "user-repository-null").await?;
        assert!(
            updated_at_drift < 1.0,
            "updated_at is {updated_at_drift}s from UTC now"
        );
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum StampingWrite {
        LinkNullSsoUserId,
        SetSsoUserId,
        BackfillUserEmail,
    }

    #[rstest]
    #[case::link_null_sso_user_id(StampingWrite::LinkNullSsoUserId)]
    #[case::set_sso_user_id(StampingWrite::SetSsoUserId)]
    #[case::backfill_user_email(StampingWrite::BackfillUserEmail)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn sign_in_write_stamps_the_row_in_utc(
        #[case] write: StampingWrite,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-stamp", None, None).await?;
        leave_utc(&mut tx).await?;

        match write {
            StampingWrite::LinkNullSsoUserId => {
                super::link_null_sso_user_id(&mut *tx, "user-repository-stamp", "sso-stamp")
                    .await?;
            }
            StampingWrite::SetSsoUserId => {
                super::set_sso_user_id(&mut *tx, "user-repository-stamp", "sso-stamp").await?;
            }
            StampingWrite::BackfillUserEmail => {
                super::backfill_user_email(
                    &mut *tx,
                    "user-repository-stamp",
                    "stamp@example.com",
                    false,
                )
                .await?;
            }
        }

        let (_, updated_at_drift) = seconds_from_utc_now(&mut tx, "user-repository-stamp").await?;
        assert!(
            updated_at_drift < 1.0,
            "updated_at is {updated_at_drift}s from UTC now"
        );
        Ok(())
    }

    fn sign_in(
        user_id: &str,
        sso_user_id: Option<&str>,
        user_email: Option<&str>,
        email_verified: Option<bool>,
        links_any_user: bool,
    ) -> SignIn {
        SignIn {
            user_id: user_id.to_owned(),
            sso_user_id: sso_user_id.map(str::to_owned),
            user_email: user_email.map(str::to_owned),
            email_verified,
            links_any_user,
        }
    }

    /// Rows: `own` has no SSO id and no email, `linked` holds `sso-linked`, `unlinked` has `shared@example.com`
    /// and no SSO id, `taken` has `taken@example.com` and holds `sso-taken`
    async fn insert_sign_in_rows(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        insert_user(tx, "own", None, None).await?;
        insert_user(tx, "linked", None, Some("sso-linked")).await?;
        insert_user(tx, "unlinked", Some("shared@example.com"), None).await?;
        insert_user(tx, "taken", Some("taken@example.com"), Some("sso-taken")).await
    }

    #[rstest]
    #[case::by_id_links_its_own_id(
        sign_in("own", Some("own"), None, None, false),
        true,
        Some("own"),
        Some("own"),
        None
    )]
    #[case::by_id_leaves_a_foreign_sso_id(
        sign_in("own", Some("sso-x"), None, None, false),
        false,
        Some("own"),
        None,
        None
    )]
    #[case::by_id_under_links_any_user_does_not_link(
        sign_in("own", Some("own"), None, None, true),
        false,
        Some("own"),
        None,
        None
    )]
    #[case::by_sso_id(
        sign_in("new", Some("sso-linked"), Some("shared@example.com"), None, false),
        false,
        Some("linked"),
        Some("sso-linked"),
        None
    )]
    #[case::by_email_links_the_sso_id(
        sign_in("new", Some("sso-new"), Some("Shared@Example.com"), Some(true), false),
        true,
        Some("unlinked"),
        Some("sso-new"),
        None
    )]
    #[case::unverified_email_is_skipped(
        sign_in("new", Some("sso-new"), Some("shared@example.com"), Some(false), false),
        false,
        None,
        None,
        None
    )]
    #[case::unverified_email_under_links_any_user(
        sign_in("new", None, Some("shared@example.com"), Some(false), true),
        false,
        Some("unlinked"),
        None,
        None
    )]
    #[case::linked_email_is_skipped(
        sign_in("new", Some("sso-new"), Some("taken@example.com"), None, false),
        false,
        None,
        None,
        None
    )]
    #[case::email_without_sso_id(
        sign_in("new", None, Some("taken@example.com"), None, false),
        false,
        Some("taken"),
        Some("sso-taken"),
        None
    )]
    #[case::links_any_user_links_later(sign_in("new", Some("sso-new"), Some("taken@example.com"), None, true), false, Some("taken"), Some("sso-taken"), Some(("taken", "sso-new")))]
    #[case::no_email(
        sign_in("new", Some("sso-new"), None, None, false),
        false,
        None,
        None,
        None
    )]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn resolve(
        #[case] sign_in: SignIn,
        #[case] linked: bool,
        #[case] expected: Option<&str>,
        #[case] stored_sso_user_id: Option<&str>,
        #[case] link_later: Option<(&str, &str)>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_sign_in_rows(&mut tx).await?;

        let resolved = resolve_once(&mut OneTransaction(&mut tx), &sign_in, Side::Read).await?;
        let stored = match expected {
            Some(user_id) => super::find_user(&mut *tx, Some(user_id), None)
                .await?
                .and_then(|user| user.sso_user_id),
            None => None,
        };

        assert_eq!(
            (
                user_ids(resolved.user),
                resolved.linked,
                resolved.link_later,
                stored
            ),
            (
                expected.map(str::to_owned),
                linked,
                link_later.map(|(user_id, sso)| (user_id.to_owned(), sso.to_owned())),
                stored_sso_user_id.map(str::to_owned),
            )
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_sign_in_that_loses_the_link_race_gets_the_user_that_won(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "race-a", Some("race@example.com"), None).await?;
        insert_user(&mut tx, "race-b", None, None).await?;
        let sign_in = sign_in(
            "new",
            Some("sso-race"),
            Some("race@example.com"),
            None,
            false,
        );

        let mut racing = RaceAfterEmailRead {
            tx: &mut tx,
            winner: "race-b",
            sso_user_id: "sso-race",
            reads: 0,
        };
        let resolved = resolve_once(&mut racing, &sign_in, Side::Read).await?;

        assert_eq!(user_ids(resolved.user).as_deref(), Some("race-b"));
        Ok(())
    }

    /// One transaction for every step that, once the email lookup has read, links `sso_user_id` to `winner`
    /// before the resolve tries to link it, the way a concurrent sign-in would
    struct RaceAfterEmailRead<'t, 'c> {
        tx: &'t mut Transaction<'c, Postgres>,
        winner: &'static str,
        sso_user_id: &'static str,
        reads: usize,
    }

    impl Connections for RaceAfterEmailRead<'_, '_> {
        async fn with<T>(
            &mut self,
            side: Side,
            step: impl for<'e> AsyncFnOnce(
                Statements<&'e mut PgConnection>,
            ) -> Result<T, litellm_db::Error>,
        ) -> Result<T, litellm_db::Error> {
            if side == Side::Writer && self.reads == 2 {
                super::link_null_sso_user_id(&mut **self.tx, self.winner, self.sso_user_id).await?;
            }
            self.reads += 1;
            // The losing link fails on the unique SSO id, which aborts a transaction unless a savepoint holds it
            let mut savepoint = sqlx::Connection::begin(&mut **self.tx).await?;
            let result = step(Statements::new(&mut *savepoint, false)).await;
            savepoint.rollback().await?;
            result
        }
    }

    /// How many seconds the row's `created_at` and `updated_at` are from now in UTC
    async fn seconds_from_utc_now(
        tx: &mut Transaction<'_, Postgres>,
        user_id: &str,
    ) -> Result<(f64, f64), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        sqlx::query_as(
            r#"
            SELECT abs(extract(epoch FROM created_at - (now() AT TIME ZONE 'UTC')))::float8,
                   abs(extract(epoch FROM updated_at - (now() AT TIME ZONE 'UTC')))::float8
            FROM "LiteLLM_UserTable"
            WHERE user_id = $1
            "#,
        )
        .bind(user_id)
        .fetch_one(&mut **tx)
        .await
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn set_role_returns_the_stored_row_and_stamps_it_in_utc(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(
            &mut tx,
            "user-repository-role",
            Some("role@example.com"),
            None,
        )
        .await?;
        insert_user(&mut tx, "user-repository-bystander", None, None).await?;
        insert_membership(&mut tx, "user-repository-role").await?;
        leave_utc(&mut tx).await?;

        let updated = super::set_user_role(&mut *tx, "user-repository-role", "proxy_admin")
            .await?
            .ok_or("no row came back")?;

        let stored = super::find_user(&mut *tx, Some("user-repository-role"), None).await?;
        let bystander = super::find_user(&mut *tx, Some("user-repository-bystander"), None)
            .await?
            .ok_or("bystander row missing")?;
        let (_, updated_at_drift) = seconds_from_utc_now(&mut tx, "user-repository-role").await?;
        assert_eq!(
            (
                updated.user_role.as_deref(),
                updated.organization_memberships.len(),
                bystander.user_role,
            ),
            (Some("proxy_admin"), 1, None)
        );
        assert_eq!(Some(updated), stored);
        assert!(
            updated_at_drift < 1.0,
            "updated_at is {updated_at_drift}s from UTC now"
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn set_role_on_a_missing_user_writes_nothing(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(&mut tx, "user-repository-bystander", None, None).await?;

        let updated =
            super::set_user_role(&mut *tx, "user-repository-missing", "proxy_admin").await?;

        let bystander = super::find_user(&mut *tx, Some("user-repository-bystander"), None)
            .await?
            .ok_or("bystander row missing")?;
        assert_eq!((updated, bystander.user_role), (None, None));
        Ok(())
    }

    fn configured_defaults() -> Result<NewUserDefaults, jiff::Error> {
        Ok(NewUserDefaults {
            user_role: Some("internal_user_viewer".to_owned()),
            max_budget: Some(12.5),
            budget_duration: Some("30d".to_owned()),
            budget_reset_at: Some("2026-12-01T00:00:00.250Z".parse()?),
            models: Some(vec!["gpt-4o".to_owned()]),
            budget_limits: Some(serde_json::json!([{"budget_duration": "1d", "max_budget": 1.0}])),
            tpm_limit: Some(1000),
            rpm_limit: Some(60),
            max_parallel_requests: Some(4),
            user_alias: Some("new hire".to_owned()),
            team_id: Some("team-default".to_owned()),
            organization_id: Some("org-default".to_owned()),
            object_permission_id: Some("permission-default".to_owned()),
            password_reset_required: Some(true),
            metadata: Some(serde_json::json!({"source": "jwt"})),
            allowed_cache_controls: Some(vec!["no-cache".to_owned()]),
            policies: Some(vec!["policy-default".to_owned()]),
            model_max_budget: Some(serde_json::json!({"gpt-4o": 5.0})),
        })
    }

    async fn insert_rows_the_defaults_point_at(
        tx: &mut Transaction<'_, Postgres>,
    ) -> Result<(), sqlx::Error> {
        insert_budget(tx, "budget-default").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(
            r#"
            WITH permission AS (
                INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id) VALUES ('permission-default')
            )
            INSERT INTO "LiteLLM_OrganizationTable"
                (organization_id, organization_alias, budget_id, created_by, updated_by)
            VALUES ('org-default', 'default', 'budget-default', 'db-query-test', 'db-query-test')
            "#,
        )
        .execute(&mut **tx)
        .await?;
        Ok(())
    }

    fn without_timestamps(user: &super::User) -> Result<serde_json::Value, serde_json::Error> {
        let mut row = serde_json::to_value(user)?;
        if let Some(columns) = row.as_object_mut() {
            columns.remove("created_at");
            columns.remove("updated_at");
        }
        Ok(row)
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn insert_stores_the_sign_in_and_the_defaults_stamped_in_utc(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        insert_rows_the_defaults_point_at(&mut tx).await?;
        let sign_in = sign_in("new", Some("sso-new"), Some("New@Example.com"), None, false);

        let inserted = insert_once(
            &mut OneTransaction(&mut tx),
            &sign_in,
            &configured_defaults()?,
        )
        .await?;

        let Inserted::Created(user) = inserted else {
            return Err(format!("expected a created user, got {inserted:?}").into());
        };
        let (created_at_drift, updated_at_drift) = seconds_from_utc_now(&mut tx, "new").await?;
        assert_eq!(
            without_timestamps(&user)?,
            serde_json::json!({
                "user_id": "new",
                "user_alias": "new hire",
                "team_id": "team-default",
                "sso_user_id": "sso-new",
                "organization_id": "org-default",
                "object_permission_id": "permission-default",
                "password_reset_required": true,
                "last_breach_check_at": null,
                "teams": [],
                "user_role": "internal_user_viewer",
                "max_budget": 12.5,
                "budget_limits": [{"budget_duration": "1d", "max_budget": 1.0}],
                "spend": 0.0,
                "user_email": "New@Example.com",
                "models": ["gpt-4o"],
                "metadata": {"source": "jwt"},
                "max_parallel_requests": 4,
                "tpm_limit": 1000,
                "rpm_limit": 60,
                "budget_duration": "30d",
                "budget_reset_at": "2026-12-01T00:00:00.250+00:00",
                "allowed_cache_controls": ["no-cache"],
                "policies": ["policy-default"],
                "model_spend": {},
                "model_max_budget": {"gpt-4o": 5.0},
                "organization_memberships": [],
            })
        );
        assert_eq!(
            Some(user),
            super::find_user(&mut *tx, Some("new"), None).await?
        );
        assert!(
            created_at_drift < 1.0 && updated_at_drift < 1.0,
            "created_at is {created_at_drift}s and updated_at {updated_at_drift}s from UTC now"
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn insert_without_defaults_leaves_their_columns_unset(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let sign_in = sign_in("bare", None, None, None, false);

        insert_once(
            &mut OneTransaction(&mut tx),
            &sign_in,
            &NewUserDefaults::default(),
        )
        .await?;

        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        let unset: bool = sqlx::query_scalar(
            r#"
            SELECT num_nulls(user_email, sso_user_id, user_role, max_budget, budget_duration, budget_reset_at,
                             models, budget_limits, tpm_limit, rpm_limit, max_parallel_requests, user_alias,
                             team_id, organization_id, object_permission_id, password_reset_required) = 16
                   AND (metadata, allowed_cache_controls, policies, model_max_budget)
                       = ('{}'::jsonb, '{}'::text[], '{}'::text[], '{}'::jsonb)
            FROM "LiteLLM_UserTable"
            WHERE user_id = 'bare'
            "#,
        )
        .fetch_one(&mut *tx)
        .await?;
        assert!(unset);
        Ok(())
    }

    #[rstest]
    #[case::free("fresh@example.com", false, Some("fresh@example.com"))]
    #[case::held_by_another_user_ignoring_case("OWNER@example.com", false, None)]
    #[case::held_but_links_any_user("owner@example.com", true, Some("owner@example.com"))]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn insert_stores_an_email_only_while_no_other_user_holds_it(
        #[case] user_email: &str,
        #[case] links_any_user: bool,
        #[case] expected: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_user(
            &mut tx,
            "user-repository-owner",
            Some("Owner@Example.com"),
            None,
        )
        .await?;
        let sign_in = sign_in("new", None, Some(user_email), None, links_any_user);

        insert_once(
            &mut OneTransaction(&mut tx),
            &sign_in,
            &NewUserDefaults::default(),
        )
        .await?;

        let stored = super::find_user(&mut *tx, Some("new"), None)
            .await?
            .ok_or("user row missing")?;
        assert_eq!(stored.user_email.as_deref(), expected);
        Ok(())
    }

    #[rstest]
    #[case::stored(false, Some("sso-new"))]
    #[case::left_to_the_background_link_under_links_any_user(true, None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn insert_stores_the_sso_id_only_while_links_any_user_is_off(
        #[case] links_any_user: bool,
        #[case] expected: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let sign_in = sign_in("new", Some("sso-new"), None, None, links_any_user);

        insert_once(
            &mut OneTransaction(&mut tx),
            &sign_in,
            &NewUserDefaults::default(),
        )
        .await?;

        let stored = super::find_user(&mut *tx, Some("new"), None)
            .await?
            .ok_or("user row missing")?;
        assert_eq!(stored.sso_user_id.as_deref(), expected);
        Ok(())
    }

    #[rstest]
    #[case::the_id_is_taken(sign_in("own", None, Some("own@example.com"), None, false), "own")]
    #[case::the_sso_id_is_taken(sign_in("new", Some("sso-linked"), None, None, false), "linked")]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn insert_that_conflicts_returns_the_stored_user_and_writes_nothing(
        #[case] sign_in: SignIn,
        #[case] winner: &str,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_sign_in_rows(&mut tx).await?;
        let before = super::find_user(&mut *tx, Some(winner), None).await?;

        let inserted = insert_once(
            &mut OneTransaction(&mut tx),
            &sign_in,
            &configured_defaults()?,
        )
        .await?;

        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        let users: i64 = sqlx::query_scalar(
            r#"SELECT count(*) FROM "LiteLLM_UserTable" WHERE user_id IN ('own', 'new')"#,
        )
        .fetch_one(&mut *tx)
        .await?;
        assert_eq!(
            (inserted, user_ids(before.clone()).as_deref(), users),
            (Inserted::Conflict(before), Some(winner), 1)
        );
        Ok(())
    }

    #[rstest]
    #[case::object(serde_json::json!({"department": {"id": 1}, "scim_active": true}), serde_json::json!({"department": {"id": 1}, "scim_active": false}))]
    #[case::scalar(serde_json::json!("legacy"), serde_json::json!({"scim_active": false}))]
    #[case::array(serde_json::json!([true]), serde_json::json!({"scim_active": false}))]
    #[case::null(serde_json::Value::Null, serde_json::json!({"scim_active": false}))]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn deactivation_preserves_the_stored_object_and_returns_the_updated_value(
        #[case] metadata: serde_json::Value,
        #[case] expected: serde_json::Value,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let id = "ldap/ü";
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(r#"INSERT INTO "LiteLLM_UserTable" (user_id, metadata) VALUES ($1, $2)"#)
            .bind(id)
            .bind(metadata)
            .execute(&mut *tx)
            .await?;
        let result = super::deactivate(&mut *tx, id)
            .await?
            .ok_or("missing user")?;
        let stored = super::deactivate(&mut *tx, id)
            .await?
            .ok_or("missing user")?;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(result.get())?,
            expected
        );
        assert_eq!(result, stored);
        assert!(super::deactivate(&mut *tx, "missing").await?.is_none());
        Ok(())
    }

    async fn insert_lens_users(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"INSERT INTO "LiteLLM_UserTable"
                   (user_id, lens_self_opted_out, lens_admin_excluded, updated_at)
               VALUES ('lens-a', false, true, '2026-01-01'),
                      ('lens-b', true, false, '2026-01-01'),
                      ('lens-c/ü', true, true, '2026-01-01'),
                      ('lens-d', DEFAULT, DEFAULT, '2026-01-01')"#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[case::neither("lens-a", None, None, Some((false, true)))]
    #[case::opts_out("lens-a", Some(true), None, Some((true, true)))]
    #[case::opts_back_in("lens-b", Some(false), None, Some((false, false)))]
    #[case::excludes("lens-d", None, Some(true), Some((false, true)))]
    #[case::clears_the_exclusion_only("lens-c/ü", None, Some(false), Some((true, false)))]
    #[case::both("lens-d", Some(true), Some(true), Some((true, true)))]
    #[case::missing("lens-missing", Some(true), Some(true), None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn lens_privacy_changes_only_the_settings_given(
        #[case] user_id: &str,
        #[case] opted_out: Option<bool>,
        #[case] excluded: Option<bool>,
        #[case] expected: Option<(bool, bool)>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_lens_users(&mut tx).await?;

        let updated = super::set_lens_privacy(&mut *tx, user_id, opted_out, excluded).await?;
        let stored = super::find_lens_privacy(&mut *tx, user_id).await?;

        let expected = expected.map(|(opted_out, excluded)| super::LensPrivacy {
            opted_out,
            excluded,
        });
        assert_eq!((&updated, &stored), (&expected, &expected));
        Ok(())
    }

    #[rstest]
    #[case::first_page(None, 1, &["lens-a"])]
    #[case::past_the_cursor(Some("lens-a"), 5, &["lens-c/ü"])]
    #[case::past_the_last(Some("lens-d"), 5, &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn lens_exclusions_are_paged_by_id(
        #[case] cursor: Option<&str>,
        #[case] limit: i64,
        #[case] expected: &[&str],
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_lens_users(&mut tx).await?;

        assert_eq!(
            super::find_lens_exclusions(&mut *tx, cursor, limit).await?,
            expected
        );
        Ok(())
    }

    #[rstest]
    #[case::every_reason(&["lens-a", "lens-b", "lens-c/ü", "lens-d", "lens-missing"], &["lens-a", "lens-b", "lens-c/ü"])]
    #[case::none_asked(&[], &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn blocked_lens_owners_opted_out_or_were_excluded(
        #[case] user_ids: &[&str],
        #[case] expected: &[&str],
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_lens_users(&mut tx).await?;
        let user_ids: Vec<String> = user_ids.iter().map(|&id| id.to_owned()).collect();

        let mut blocked = super::find_blocked_lens_owners(&mut *tx, &user_ids).await?;
        blocked.sort();

        assert_eq!(blocked, expected);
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
    async fn user_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let before = super::count_records(&mut *tx).await?;
        let id = seed_record(&mut tx, r#"
                WITH object_permission_row AS (
                    INSERT INTO "LiteLLM_ObjectPermissionTable" ("object_permission_id")
                    VALUES ($1::text)
                    RETURNING "object_permission_id"
                ),
                user_row AS (
                    INSERT INTO "LiteLLM_UserTable" (
                            "budget_limits", "user_id", "object_permission_id", "password",
                            "user_email"
                        )
                    VALUES (
                            '{"text":"A, 한","values":[null,2]}'::jsonb, $1::text, $1::text, $1::text,
                            $1::text
                        )
                    RETURNING "user_id"
                ),
                budget_row AS (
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
                organization_membership_row AS (
                    INSERT INTO "LiteLLM_OrganizationMembership" ("user_id", "organization_id")
                    VALUES ($1::text, $1::text)
                    RETURNING "user_id"
                )
                SELECT "user_id"::text FROM user_row
            "#, &key).await?;
        let row = projected_record(
            super::record_by_user_id(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["budget_limits"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_user_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        let row = projected_record(
            super::record_by_user_id_with_organization_memberships(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        assert_eq!(row["organization_memberships"][0]["user_id"], key);
        assert!(
            super::record_by_user_id_with_organization_memberships(&mut *tx, "missing")
                .await?
                .is_none()
        );
        assert_eq!(super::count_records(&mut *tx).await?, before + 1);
        projected_record(
            super::records_by_created_at_desc_take_skip(&mut *tx, 100000, 0).await?,
            "user_id",
            &id,
        )?;
        projected_record(
            super::records_by_user_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::records_by_user_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        let row = projected_record(
            super::record_by_user_id_with_object_permission(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        assert!(
            super::record_by_user_id_with_object_permission(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_user_id(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        projected_record(
            super::first_record_by_user_email(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::first_record_by_user_email(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_created_at_desc(&mut *tx).await?,
            "user_id",
            &id,
        )?;
        projected_record(
            super::records_by_password_set(&mut *tx).await?,
            "user_id",
            &id,
        )?;
        projected_record(
            super::records_by_user_id_in_and_user_email(&mut *tx, std::slice::from_ref(&key), &key)
                .await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::records_by_user_id_in_and_user_email(&mut *tx, &[], &key)
                .await?
                .is_empty()
        );
        Ok(())
    }
}
