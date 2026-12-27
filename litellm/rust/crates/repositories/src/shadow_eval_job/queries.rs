pub(super) async fn records_by_stopped_at_null_and_ends_at_gt(
    executor: impl sqlx::PgExecutor<'_>,
    ends_at_gt: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_job/queries/records_by_stopped_at_null_and_ends_at_gt.sql",
        ends_at_gt
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_group_id(
    executor: impl sqlx::PgExecutor<'_>,
    group_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_job/queries/records_by_group_id.sql",
        group_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn release_expired_claims(
    executor: impl sqlx::PgExecutor<'_>,
    target_ids: &[String],
    target_type: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/shadow_eval_job/queries/release_expired_claims.sql",
        target_ids,
        target_type
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn active_claims(
    executor: impl sqlx::PgExecutor<'_>,
    direction: &str,
    keys: &[String],
    teams: &[String],
    users: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_job/queries/active_claims.sql",
        direction,
        keys,
        teams,
        users
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn claim_legs(
    executor: impl sqlx::PgExecutor<'_>,
    legs: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/shadow_eval_job/queries/claim_legs.sql",
        sqlx::types::Json(legs) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn seed_funnel(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/shadow_eval_job/queries/seed_funnel.sql", job_ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn funnel_totals(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/shadow_eval_job/queries/funnel_totals.sql", job_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn jobs_by_target(
    executor: impl sqlx::PgExecutor<'_>,
    take: i32,
    target_type: &str,
    target_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_job/queries/jobs_by_target.sql",
        take,
        target_type,
        target_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn latest_jobs(
    executor: impl sqlx::PgExecutor<'_>,
    take: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/shadow_eval_job/queries/latest_jobs.sql", take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn stop_job(
    executor: impl sqlx::PgExecutor<'_>,
    job_id: &str,
    operator: &str,
    stopped_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/shadow_eval_job/queries/stop_job.sql",
        job_id,
        operator,
        stopped_at
    )
    .execute(executor)
    .await?
    .rows_affected())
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
    async fn shadow_eval_job_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_ShadowEvalJob" (
                        "id", "group_id", "target_id", "router_name",
                        "judge_model", "shadow_percentage", "max_turns", "ends_at"
                    )
                VALUES (
                        $1::text, $1::text, $1::text, $1::text,
                        $1::text, 2.75, 7, TIMESTAMP '2026-01-02 10:11:12.345'
                    )
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(
            super::records_by_stopped_at_null_and_ends_at_gt(
                &mut *tx,
                "2026-01-01T00:00:00Z".parse()?,
            )
            .await?,
            "id",
            &id,
        )?;
        projected_record(super::records_by_group_id(&mut *tx, &key).await?, "id", &id)?;
        assert!(
            super::records_by_group_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        Ok(())
    }
}
