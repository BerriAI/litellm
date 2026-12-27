pub(super) async fn add_funnel_events(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::AddFunnelEventsParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::AddFunnelEventsParams {
        job_id,
        not_sampled,
        same_model,
        unjudgeable,
        shed,
        withheld,
    } = input;
    Ok(sqlx::query_file!(
        "src/shadow_eval_funnel/queries/add_funnel_events.sql",
        job_id,
        not_sampled,
        same_model,
        unjudgeable,
        shed,
        withheld
    )
    .execute(executor)
    .await?
    .rows_affected())
}
