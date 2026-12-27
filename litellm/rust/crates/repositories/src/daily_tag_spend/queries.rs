pub(super) async fn upsert_daily_tag(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_tag_spend/queries/upsert_daily_tag.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn tag_activity(
    executor: impl sqlx::PgExecutor<'_>,
    api_keys: Option<&[String]>,
    start_date: Option<&str>,
    end_date: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/tag_activity.sql",
        api_keys,
        start_date,
        end_date
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn deprecation_tags(
    executor: impl sqlx::PgExecutor<'_>,
    api_keys: &[String],
    model: &str,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/deprecation_tags.sql",
        api_keys,
        model,
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn daily_active_users(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    tags: &[String],
    pattern: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/daily_active_users.sql",
        start,
        end,
        tags,
        pattern
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn monthly_active_users(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::MonthlyActiveUsersParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::MonthlyActiveUsersParams {
        start,
        end,
        tags,
        pattern,
        periods,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/monthly_active_users.sql",
        start,
        end,
        tags,
        pattern,
        periods
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn usage_by_tag(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    tags: &[String],
    pattern: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/usage_by_tag.sql",
        start,
        end,
        tags,
        pattern
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn weekly_active_users(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::WeeklyActiveUsersParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::WeeklyActiveUsersParams {
        start,
        end,
        tags,
        pattern,
        periods,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/weekly_active_users.sql",
        start,
        end,
        tags,
        pattern,
        periods
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn distinct_user_agent_tags(
    executor: impl sqlx::PgExecutor<'_>,
    max_tags: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/distinct_user_agent_tags.sql",
        max_tags
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn usage_for_selected_tags(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    tags: &[String],
    pattern: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_tag_spend/queries/usage_for_selected_tags.sql",
        start,
        end,
        tags,
        pattern
    )
    .fetch_all(executor)
    .await?)
}
