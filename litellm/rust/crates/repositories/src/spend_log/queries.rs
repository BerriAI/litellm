//! Sums of `LiteLLM_SpendLogs.spend` for one key, team or user since a window start
//!
//! The spend log ledger's statements on `LiteLLM_SpendLogs` and `LiteLLM_SpendLogDelivery` sit here too,
//! mirroring the Python ledger writer (`SpendLogsRepository._insert_ledger`).

use chrono::NaiveDateTime;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use super::SpendLogOwner;

macro_rules! window_spend_sql {
    ($column:literal) => {
        concat!(
            r#"SELECT COALESCE(SUM(spend), 0) FROM "LiteLLM_SpendLogs" WHERE "#,
            $column,
            r#" = $1 AND "startTime" >= $2"#
        )
    };
}

pub(super) async fn window_spend(
    executor: impl PgExecutor<'_>,
    owner: SpendLogOwner,
    owner_id: &str,
    since: NaiveDateTime,
) -> Result<f64, Error> {
    let sql = match owner {
        SpendLogOwner::Key => window_spend_sql!("api_key"),
        SpendLogOwner::Team => window_spend_sql!("team_id"),
        SpendLogOwner::User => window_spend_sql!(r#""user""#),
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "The column comes from matching SpendLogOwner, so the SQL is one of three static strings"
    )]
    let query = sqlx::query_scalar::<_, f64>(sql);
    Ok(query.bind(owner_id).bind(since).fetch_one(executor).await?)
}

/// Inserts the request logs in `records` (a JSON array of `LiteLLM_SpendLogs` rows), skipping
/// any `request_id` already stored, and returns the ids it inserted.
pub(super) async fn insert_spend_log_rows(
    executor: impl PgExecutor<'_>,
    records: Json<impl serde::Serialize + Send + Sync>,
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/insert_spend_log_rows.sql",
        records as _
    )
    .fetch_all(executor)
    .await?)
}

/// Inserts the deliveries in `payloads` (a JSON array of delivery rows), skipping any
/// `delivery_id` already stored, and returns the ids it accepted.
pub(super) async fn insert_spend_log_deliveries(
    executor: impl PgExecutor<'_>,
    payloads: impl serde::Serialize + Send + Sync,
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/insert_spend_log_deliveries.sql",
        Json(payloads) as _
    )
    .fetch_all(executor)
    .await?)
}

/// Which of the settle-once `request_ids` a pre-ledger cost row already charged.
pub(super) async fn spend_log_jobs_charged_by_legacy(
    executor: impl PgExecutor<'_>,
    request_ids: &[String],
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/select_spend_log_jobs_charged_by_legacy.sql",
        request_ids
    )
    .fetch_all(executor)
    .await?)
}

/// Removes the deliveries in `delivery_ids`.
pub(super) async fn delete_spend_log_deliveries(
    executor: impl PgExecutor<'_>,
    delivery_ids: &[String],
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/spend_log/queries/delete_spend_log_deliveries.sql",
        delivery_ids
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn record_by_request_id(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/record_by_request_id.sql", request_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_request_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    request_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/records_by_request_id_in.sql",
        request_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_start_time_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/records_by_start_time_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn branch_spend(
    executor: impl sqlx::PgExecutor<'_>,
    start_date: &str,
    end_date: &str,
    repositories: &serde_json::value::RawValue,
    casefold_repo: bool,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/branch_spend.sql",
        start_date,
        end_date,
        sqlx::types::Json(repositories) as _,
        casefold_repo
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn interaction_billed(
    executor: impl sqlx::PgExecutor<'_>,
    interaction_id: &str,
) -> Result<bool, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/interaction_billed.sql",
        interaction_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn key_window_seed(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/key_window_seed.sql",
        entity_id,
        start_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn key_window_seed_before_batch(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
    before: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/key_window_seed_before_batch.sql",
        entity_id,
        start_at,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_window_seed(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/team_window_seed.sql",
        entity_id,
        start_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_window_seed_before_batch(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
    before: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/team_window_seed_before_batch.sql",
        entity_id,
        start_at,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_window_seed(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_window_seed.sql",
        entity_id,
        start_at
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_window_seed_before_batch(
    executor: impl sqlx::PgExecutor<'_>,
    entity_id: &str,
    start_at: chrono::DateTime<chrono::Utc>,
    before: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_window_seed_before_batch.sql",
        entity_id,
        start_at,
        before
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn take_over_zero_cost_log(
    executor: impl sqlx::PgExecutor<'_>,
    request_id: &str,
    call_type: &str,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log/queries/take_over_zero_cost_log.sql",
        request_id,
        call_type,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn cache_activity_groups(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CacheActivityGroupsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::CacheActivityGroupsParams {
        start,
        end,
        aliases,
        models,
        excluded,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/cache_activity_groups.sql",
        start,
        end,
        sqlx::types::Json(aliases) as _,
        sqlx::types::Json(models) as _,
        sqlx::types::Json(excluded) as _,
        unrestricted,
        owner,
        sqlx::types::Json(teams) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn cache_activity_errors(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CacheActivityErrorsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::CacheActivityErrorsParams {
        start,
        end,
        aliases,
        models,
        excluded,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/cache_activity_errors.sql",
        start,
        end,
        sqlx::types::Json(aliases) as _,
        sqlx::types::Json(models) as _,
        sqlx::types::Json(excluded) as _,
        unrestricted,
        owner,
        sqlx::types::Json(teams) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn cache_key_alias_options(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CacheKeyAliasOptionsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::CacheKeyAliasOptionsParams {
        start,
        end,
        excluded,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/cache_key_alias_options.sql",
        start,
        end,
        sqlx::types::Json(excluded) as _,
        unrestricted,
        owner,
        sqlx::types::Json(teams) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn cache_model_options(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CacheModelOptionsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::CacheModelOptionsParams {
        start,
        end,
        excluded,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/cache_model_options.sql",
        start,
        end,
        sqlx::types::Json(excluded) as _,
        unrestricted,
        owner,
        sqlx::types::Json(teams) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn prompt_caching_requests(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::PromptCachingRequestsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::PromptCachingRequestsParams {
        start,
        end,
        take,
        cursor_time,
        cursor_id,
        selection,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/prompt_caching_requests.sql",
        start,
        end,
        take,
        cursor_time,
        cursor_id,
        selection
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_spend_by_user(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::TeamSpendByUserParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::TeamSpendByUserParams {
        start,
        end,
        teams,
        owner,
        key_scope,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/team_spend_by_user.sql",
        start,
        end,
        teams,
        owner,
        key_scope
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn alias_history(
    executor: impl sqlx::PgExecutor<'_>,
    digests: &[String],
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    probe_size: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/alias_history.sql",
        digests,
        start,
        end,
        probe_size
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn global_activity(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/global_activity.sql", start, end)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn user_activity(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_activity.sql",
        start,
        end,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn activity_by_model(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/activity_by_model.sql", start, end)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn user_model_activity(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_model_activity.sql",
        start,
        end,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_provider_spend(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_provider_spend.sql",
        start,
        end,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn global_provider_spend(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/global_provider_spend.sql",
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn report_for_key(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::ReportForKeyParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::ReportForKeyParams {
        start,
        end,
        api_key,
        team_id,
        customer_id,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/report_for_key.sql",
        start,
        end,
        api_key,
        team_id,
        customer_id
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn report_for_user(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::ReportForUserParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::ReportForUserParams {
        start,
        end,
        user_id,
        team_id,
        customer_id,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/report_for_user.sql",
        start,
        end,
        user_id,
        team_id,
        customer_id
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn report_by_customer(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    team_id: Option<&str>,
    customer_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/report_by_customer.sql",
        start,
        end,
        team_id,
        customer_id
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn report_by_key(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    team_id: Option<&str>,
    customer_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/report_by_key.sql",
        start,
        end,
        team_id,
        customer_id
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn key_model_breakdown(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    api_key: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/key_model_breakdown.sql",
        start,
        end,
        api_key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn organization_model_breakdown(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    organization_id: &str,
    team_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/organization_model_breakdown.sql",
        start,
        end,
        organization_id,
        team_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn spend_by_team_alias(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/spend_by_team_alias.sql", start, end)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn tag_totals_in_window(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/tag_totals_in_window.sql", start, end)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn team_model_breakdown(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/team_model_breakdown.sql",
        start,
        end,
        team_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_model_breakdown(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/user_model_breakdown.sql",
        start,
        end,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn all_request_tags(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/all_request_tags.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn monthly_total(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/monthly_total.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn end_user_totals(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    api_key: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/end_user_totals.sql",
        start,
        end,
        api_key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn monthly_user_key_spend(
    executor: impl sqlx::PgExecutor<'_>,
    api_key: &str,
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/monthly_user_key_spend.sql",
        api_key,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn monthly_user_spend(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/monthly_user_spend.sql", user_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn top_user_keys(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: Option<&str>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/top_user_keys.sql", user_id, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn monthly_keys(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/monthly_keys.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn top_monthly_keys(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/top_monthly_keys.sql", take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn monthly_logs(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/monthly_logs.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn monthly_key_logs(
    executor: impl sqlx::PgExecutor<'_>,
    api_key: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/monthly_key_logs.sql", api_key)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn top_monthly_models(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/top_monthly_models.sql", take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn top_user_models(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: Option<&str>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/top_user_models.sql", user_id, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn daily_team_totals(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/daily_team_totals.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn refresh_monthly_spend(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/spend_log/queries/refresh_monthly_spend.sql")
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn monthly_spend_view_kind(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/monthly_spend_view_kind.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn all_end_users(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/all_end_users.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn daily_tag_spend(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/daily_tag_spend.sql", start, end)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn selected_tag_spend(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    tags: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/selected_tag_spend.sql",
        start,
        end,
        tags
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_report(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    team_id: Option<&str>,
    customer_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/team_report.sql",
        start,
        end,
        team_id,
        customer_id
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn customer_team_report(
    executor: impl sqlx::PgExecutor<'_>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
    team_id: &str,
    customer_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/customer_team_report.sql",
        start,
        end,
        team_id,
        customer_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn disable_bitmap_scans(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/spend_log/queries/disable_bitmap_scans.sql")
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn owners_by_request(
    executor: impl sqlx::PgExecutor<'_>,
    lookup_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/owners_by_request.sql", lookup_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn payload_by_request(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::PayloadByRequestParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::PayloadByRequestParams {
        lookup_id,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/payload_by_request.sql",
        lookup_id,
        unrestricted,
        owner,
        teams
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn owners_by_call(
    executor: impl sqlx::PgExecutor<'_>,
    lookup_id: &str,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/owners_by_call.sql",
        lookup_id,
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn payload_by_call(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::PayloadByCallParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::PayloadByCallParams {
        lookup_id,
        start,
        end,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/payload_by_call.sql",
        lookup_id,
        start,
        end,
        unrestricted,
        owner,
        teams
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn tag_breakdown(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::TagBreakdownParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::TagBreakdownParams {
        unrestricted,
        owner,
        teams,
        start,
        end,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/tag_breakdown.sql",
        unrestricted,
        owner,
        teams,
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn session_logs(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SessionLogsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::SessionLogsParams {
        session_id,
        take,
        skip,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/session_logs.sql",
        session_id,
        take,
        skip,
        unrestricted,
        owner,
        teams
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn daily_summary(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::DailySummaryParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::DailySummaryParams {
        start,
        end,
        api_key,
        request_id,
        user_id,
        organizations,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/daily_summary.sql",
        start,
        end,
        api_key,
        request_id,
        user_id,
        organizations
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn session_totals(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SessionTotalsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::SessionTotalsParams {
        session_ids,
        api_keys,
        name_size,
        take,
        organizations,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/session_totals.sql",
        session_ids,
        api_keys,
        name_size,
        take,
        organizations
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn legacy_logs(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::LegacyLogsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::LegacyLogsParams {
        start,
        end,
        api_key,
        request_id,
        user_id,
        organizations,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/legacy_logs.sql",
        start,
        end,
        api_key,
        request_id,
        user_id,
        organizations,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn count_session_logs(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CountSessionLogsParams<'_>,
) -> Result<i64, litellm_db::Error> {
    let super::CountSessionLogsParams {
        session_id,
        unrestricted,
        owner,
        teams,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/count_session_logs.sql",
        session_id,
        unrestricted,
        owner,
        teams
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn referenced_turns(
    executor: impl sqlx::PgExecutor<'_>,
    ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/referenced_turns.sql", ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn owned_session_turns(
    executor: impl sqlx::PgExecutor<'_>,
    ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/owned_session_turns.sql", ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn owned_turns_on_path(
    executor: impl sqlx::PgExecutor<'_>,
    ids: &[String],
    path: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/owned_turns_on_path.sql", ids, path)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn earlier_owned_turns(
    executor: impl sqlx::PgExecutor<'_>,
    ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/earlier_owned_turns.sql", ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn tool_call_page(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::ToolCallPageParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::ToolCallPageParams {
        start,
        end,
        user_id,
        team_id,
        server,
        tool,
        status,
        cursor,
        request_id,
        take,
        server_id,
        name,
        server_name,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/tool_call_page.sql",
        start,
        end,
        user_id,
        team_id,
        server,
        tool,
        status,
        cursor,
        request_id,
        take,
        server_id,
        name,
        server_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn estimated_rows(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log/queries/estimated_rows.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn matching_spend_logs(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/matching_spend_logs.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn insert_request_if_new(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/insert_request_if_new.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn recent_identities(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::RecentIdentitiesParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::RecentIdentitiesParams {
        start,
        end,
        end_user,
        search,
        all_rows,
        owner,
        teams,
        scan_limit,
        take,
        skip,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/recent_identities.sql",
        start,
        end,
        end_user,
        search,
        all_rows,
        owner,
        teams,
        scan_limit,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn latency_per_token(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::LatencyPerTokenParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::LatencyPerTokenParams {
        model_group,
        start,
        end,
        api_key,
        customer,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/latency_per_token.sql",
        model_group,
        start,
        end,
        api_key,
        customer
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn slow_model_responses(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SlowModelResponsesParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::SlowModelResponsesParams {
        threshold_seconds,
        model_group,
        start,
        end,
        api_key,
        customer,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/slow_model_responses.sql",
        threshold_seconds,
        model_group,
        start,
        end,
        api_key,
        customer
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn request_first_token_time(
    executor: impl sqlx::PgExecutor<'_>,
    model_group: Option<&str>,
    start: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/request_first_token_time.sql",
        model_group,
        start
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn daily_first_token_time(
    executor: impl sqlx::PgExecutor<'_>,
    model_group: Option<&str>,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/daily_first_token_time.sql",
        model_group,
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn count_filtered_logs(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::CountFilteredLogsParams<'_>,
) -> Result<i64, litellm_db::Error> {
    let super::CountFilteredLogsParams {
        filters:
            super::SpendLogFilters {
                criteria,
                start,
                end,
                organizations,
                scope_keys,
                teams,
                excluded_keys,
            },
        by_session,
        limit,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/count_filtered_logs.sql",
        sqlx::types::Json(criteria) as _,
        start,
        end,
        organizations,
        scope_keys,
        teams,
        excluded_keys,
        by_session,
        limit
    )
    .persistent(false)
    .fetch_one(executor)
    .await?)
}

pub(super) async fn filtered_logs(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::FilteredLogsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::FilteredLogsParams {
        filters:
            super::SpendLogFilters {
                criteria,
                start,
                end,
                organizations,
                scope_keys,
                teams,
                excluded_keys,
            },
        order_by,
        descending,
        take,
        skip,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/filtered_logs.sql",
        sqlx::types::Json(criteria) as _,
        start,
        end,
        organizations,
        scope_keys,
        teams,
        excluded_keys,
        order_by,
        descending,
        take,
        skip
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn filtered_log_sessions(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::FilteredLogsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::FilteredLogsParams {
        filters:
            super::SpendLogFilters {
                criteria,
                start,
                end,
                organizations,
                scope_keys,
                teams,
                excluded_keys,
            },
        order_by,
        descending,
        take,
        skip,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/filtered_log_sessions.sql",
        sqlx::types::Json(criteria) as _,
        start,
        end,
        organizations,
        scope_keys,
        teams,
        excluded_keys,
        order_by,
        descending,
        take,
        skip
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn session_representatives(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SessionRepresentativesParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::SessionRepresentativesParams {
        filters:
            super::SpendLogFilters {
                criteria,
                start,
                end,
                organizations,
                scope_keys,
                teams,
                excluded_keys,
            },
        sessions,
        keys,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/session_representatives.sql",
        sqlx::types::Json(criteria) as _,
        start,
        end,
        organizations,
        scope_keys,
        teams,
        excluded_keys,
        sessions,
        keys
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

pub(super) async fn scan_log_sessions(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::ScanLogSessionsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::ScanLogSessionsParams {
        filters:
            super::SpendLogFilters {
                criteria,
                start,
                end,
                organizations,
                scope_keys,
                teams,
                excluded_keys,
            },
        scan_limit,
        last_activity,
        session_key,
        api_key,
        descending,
        take,
        skip,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/spend_log/queries/scan_log_sessions.sql",
        sqlx::types::Json(criteria) as _,
        start,
        end,
        organizations,
        scope_keys,
        teams,
        excluded_keys,
        scan_limit,
        last_activity,
        session_key,
        api_key,
        descending,
        take,
        skip
    )
    .persistent(false)
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use chrono::NaiveDateTime;
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{SpendLogOwner, window_spend};
    use crate::test_support::database_pool;

    /// One log owned by `owner` in the column under test, with `other` in the other two owner columns. The column
    /// goes into the request id so the cases, which run at once, never wait on each other's primary key.
    async fn insert_spend_log(
        tx: &mut Transaction<'_, Postgres>,
        column: SpendLogOwner,
        request_id: &str,
        owner: &str,
        other: &str,
        spend: f64,
        start_time: &str,
    ) -> Result<(), sqlx::Error> {
        let (api_key, team_id, user) = match column {
            SpendLogOwner::Key => (owner, other, other),
            SpendLogOwner::Team => (other, owner, other),
            SpendLogOwner::User => (other, other, owner),
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_SpendLogs"
                (request_id, call_type, api_key, team_id, "user", spend, "startTime", "endTime")
            VALUES ($1, 'acompletion', $2, $3, $4, $5, $6::timestamp, $6::timestamp)
            "#,
        )
        .bind(format!("{request_id}-{column:?}"))
        .bind(api_key)
        .bind(team_id)
        .bind(user)
        .bind(spend)
        .bind(start_time)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    fn window_start() -> Result<NaiveDateTime, chrono::ParseError> {
        NaiveDateTime::parse_from_str("2026-08-01 00:00:00", "%Y-%m-%d %H:%M:%S")
    }

    #[rstest]
    #[case::short_day("2008-03-09")]
    #[case::long_day("2008-11-02")]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn user_activity_uses_utc_midnights_when_the_session_changes_clocks(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] date: &str,
    ) -> Result<(), Box<dyn StdError>> {
        use sqlx::Executor;

        let mut tx = database_pool?.begin().await?;
        tx.execute("SET LOCAL TIME ZONE 'America/New_York'").await?;
        let start =
            NaiveDateTime::parse_from_str(&format!("{date} 00:00:00"), "%Y-%m-%d %H:%M:%S")?;
        let owner = uuid::Uuid::new_v4().to_string();
        for (index, offset) in [0, 86_399, 86_400].into_iter().enumerate() {
            insert_spend_log(
                &mut tx,
                SpendLogOwner::User,
                &format!("{owner}-{index}"),
                &owner,
                "other",
                1.0,
                &(start + chrono::Duration::seconds(offset)).to_string(),
            )
            .await?;
        }
        let rows =
            super::user_activity(&mut *tx, start.and_utc(), start.and_utc(), Some(&owner)).await?;
        assert_eq!(rows.len(), 1);
        let row: serde_json::Value = serde_json::from_str(rows[0].0.get())?;
        assert_eq!(row["api_requests"], 2);
        Ok(())
    }

    #[rstest]
    #[case::key(SpendLogOwner::Key)]
    #[case::team(SpendLogOwner::Team)]
    #[case::user(SpendLogOwner::User)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn sums_only_the_owners_column_from_the_window_start_on(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] column: SpendLogOwner,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        for (request_id, owner, other, spend, start_time) in [
            (
                "window-before",
                "window-owner",
                "window-x",
                100.0,
                "2026-07-31 23:59:59.999",
            ),
            (
                "window-at-start",
                "window-owner",
                "window-x",
                1.25,
                "2026-08-01 00:00:00",
            ),
            (
                "window-inside",
                "window-owner",
                "window-x",
                2.5,
                "2026-08-03 12:00:00",
            ),
            (
                "window-other-column",
                "window-x",
                "window-owner",
                50.0,
                "2026-08-02 00:00:00",
            ),
        ] {
            insert_spend_log(&mut tx, column, request_id, owner, other, spend, start_time).await?;
        }

        assert_eq!(
            window_spend(&mut *tx, column, "window-owner", window_start()?).await?,
            3.75
        );
        Ok(())
    }

    #[rstest]
    #[case::key(SpendLogOwner::Key)]
    #[case::team(SpendLogOwner::Team)]
    #[case::user(SpendLogOwner::User)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn no_rows_in_the_window_is_zero(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] column: SpendLogOwner,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_spend_log(
            &mut tx,
            column,
            "window-old",
            "window-quiet-owner",
            "window-x",
            9.0,
            "2026-07-01 00:00:00",
        )
        .await?;
        let since = window_start()?;

        assert_eq!(
            window_spend(&mut *tx, column, "window-quiet-owner", since).await?,
            0.0
        );
        assert_eq!(
            window_spend(&mut *tx, column, "window-missing-owner", since).await?,
            0.0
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
    async fn spend_log_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime", "metadata")
                VALUES ($1::text, $1::text, TIMESTAMP '2026-01-02 10:11:12.345', TIMESTAMP '2026-01-02 10:11:12.345', '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "request_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_request_id(&mut *tx, &key).await?,
            "request_id",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["metadata"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_request_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_request_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "request_id",
            &id,
        )?;
        assert!(
            super::records_by_request_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_start_time_desc(&mut *tx).await?,
            "request_id",
            &id,
        )?;
        Ok(())
    }
}
