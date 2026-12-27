pub(super) async fn count_new_alerts(
    executor: impl sqlx::PgExecutor<'_>,
    cap: i32,
    added: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/performance_alert_state/queries/count_new_alerts.sql",
        cap,
        added
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn start_monitoring(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/performance_alert_state/queries/start_monitoring.sql")
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn initialize_alert_usage(
    executor: impl sqlx::PgExecutor<'_>,
    cap: i64,
    categories: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/performance_alert_state/queries/initialize_alert_usage.sql",
        cap,
        categories
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn advance_sweep(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::AdvanceSweepParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::AdvanceSweepParams {
        owner,
        day,
        scope,
        cursor,
        wrapped,
        checked,
        skipped,
        completed,
        first_scope,
        first_cursor,
    } = input;
    Ok(sqlx::query_file!(
        "src/performance_alert_state/queries/advance_sweep.sql",
        owner,
        day,
        scope,
        cursor,
        wrapped,
        checked,
        skipped,
        completed,
        first_scope,
        first_cursor
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn index_ready(
    executor: impl sqlx::PgExecutor<'_>,
    index_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/index_ready.sql",
        index_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn set_monitoring(
    executor: impl sqlx::PgExecutor<'_>,
    enabled: bool,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/performance_alert_state/queries/set_monitoring.sql",
        enabled
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn claim_sweep(
    executor: impl sqlx::PgExecutor<'_>,
    owner: &str,
    duration: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/claim_sweep.sql",
        owner,
        duration
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn monitor(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/performance_alert_state/queries/monitor.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn monitor_lock(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/performance_alert_state/queries/monitor_lock.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn gateway_page(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/gateway_page.sql",
        day,
        start,
        limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn key_page(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/key_page.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn key_next(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/key_next.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn model_page(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/model_page.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn model_next(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/model_next.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_page(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/team_page.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_next(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/team_next.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_page(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/user_page.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn user_next(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    start: &str,
    limit: i32,
    cursor: &str,
    through: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/performance_alert_state/queries/user_next.sql",
        day,
        start,
        limit,
        cursor,
        through
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn limit_scan_resources(
    transaction: &mut crate::database::Transaction<'_>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/performance_alert_state/queries/limit_scan_resources.sql")
        .execute(transaction.executor())
        .await?;
    sqlx::query_file!("src/performance_alert_state/queries/disable_scan_workers.sql")
        .execute(transaction.executor())
        .await?;
    Ok(())
}
