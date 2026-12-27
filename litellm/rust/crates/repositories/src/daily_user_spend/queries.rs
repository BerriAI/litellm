pub(super) async fn upsert_daily_user(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_user_spend/queries/upsert_daily_user.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn keys_using_model(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::KeysUsingModelParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::KeysUsingModelParams {
        model,
        start,
        end,
        offset,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/keys_using_model.sql",
        model,
        start,
        end,
        offset,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn owners_by_key(
    executor: impl sqlx::PgExecutor<'_>,
    keys: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/daily_user_spend/queries/owners_by_key.sql", keys)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn captured_daily_totals(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    providers: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/captured_daily_totals.sql",
        start,
        end,
        providers
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_keys_in_window(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    first: &str,
    last: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/user_keys_in_window.sql",
        user_id,
        first,
        last,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_alert_totals(
    executor: impl sqlx::PgExecutor<'_>,
    today: &str,
    month_start: &str,
    baseline_start: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/user_alert_totals.sql",
        today,
        month_start,
        baseline_start
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn cloudzero_usage(
    executor: impl sqlx::PgExecutor<'_>,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
    take: Option<i64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/cloudzero_usage.sql",
        start,
        end,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn focus_usage(
    executor: impl sqlx::PgExecutor<'_>,
    start: Option<chrono::DateTime<chrono::Utc>>,
    end: Option<chrono::DateTime<chrono::Utc>>,
    take: Option<i64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/focus_usage.sql",
        start,
        end,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn recorded_router_savings(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end_day: &str,
    api_key: Option<&str>,
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/recorded_router_savings.sql",
        start,
        end_day,
        api_key,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn roi_by_user_day(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/roi_by_user_day.sql",
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn usage_with_top_agent(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_user_spend/queries/usage_with_top_agent.sql",
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}
