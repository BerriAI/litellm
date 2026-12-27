pub(super) async fn finish_run(
    executor: impl sqlx::PgExecutor<'_>,
    run_id: &str,
    worker_id: &str,
    status: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/scheduled_job_run/queries/finish_run.sql",
        run_id,
        worker_id,
        status
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn prune_run_history(
    executor: impl sqlx::PgExecutor<'_>,
    job_name: &str,
    history_limit: i64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/scheduled_job_run/queries/prune_run_history.sql",
        job_name,
        history_limit
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn acquire_job_group(
    executor: impl sqlx::PgExecutor<'_>,
    lock_group: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/scheduled_job_run/queries/acquire_job_group.sql",
        lock_group
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn reap_run_leases(
    executor: impl sqlx::PgExecutor<'_>,
    lock_group: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/scheduled_job_run/queries/reap_run_leases.sql",
        lock_group
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn job_state(
    executor: impl sqlx::PgExecutor<'_>,
    job_name: &str,
    lock_group: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/scheduled_job_run/queries/job_state.sql",
        job_name,
        lock_group
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn pending_runs(
    executor: impl sqlx::PgExecutor<'_>,
    job_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/scheduled_job_run/queries/pending_runs.sql", job_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn cancel_run(
    executor: impl sqlx::PgExecutor<'_>,
    run_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/scheduled_job_run/queries/cancel_run.sql", run_id)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn claim_run(
    executor: impl sqlx::PgExecutor<'_>,
    run_id: &str,
    worker_id: &str,
    lease_seconds: f64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/scheduled_job_run/queries/claim_run.sql",
        run_id,
        worker_id,
        lease_seconds
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn schedule_run(
    executor: impl sqlx::PgExecutor<'_>,
    run_id: &str,
    job_name: &str,
    lock_group: &str,
    schedule: &str,
    scheduled_for: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/scheduled_job_run/queries/schedule_run.sql",
        run_id,
        job_name,
        lock_group,
        schedule,
        scheduled_for
    )
    .execute(executor)
    .await?
    .rows_affected())
}
