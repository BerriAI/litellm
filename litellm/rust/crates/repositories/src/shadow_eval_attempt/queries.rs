pub(super) async fn first_record_by_job_id_in_and_outcome_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    job_id_in: &[String],
    outcome: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/shadow_eval_attempt/queries/first_record_by_job_id_in_and_outcome_by_created_at_desc.sql", job_id_in, outcome).fetch_optional(executor).await?)
}

pub(super) async fn attempts_by_job(
    executor: impl sqlx::PgExecutor<'_>,
    jobs: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/shadow_eval_attempt/queries/attempts_by_job.sql", jobs)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_attempt(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/record_attempt.sql",
        sqlx::types::Json(values) as _,
        cuid1::cuid()
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn attempt_counts(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/attempt_counts.sql",
        job_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn attempts_by_tier(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/attempts_by_tier.sql",
        job_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn attempts_by_model(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/attempts_by_model.sql",
        job_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn attempts_by_leg(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/attempts_by_leg.sql",
        job_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn attempts_by_router(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/attempts_by_router.sql",
        job_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn attempt_totals(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/attempt_totals.sql",
        job_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn rubric_grade_counts(
    executor: impl sqlx::PgExecutor<'_>,
    job_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/shadow_eval_attempt/queries/rubric_grade_counts.sql",
        job_ids
    )
    .fetch_all(executor)
    .await?)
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
    async fn shadow_eval_attempt_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_ShadowEvalAttempt" ("id", "job_id", "request_id", "outcome")
                VALUES ($1::text, $1::text, $1::text, $1::text)
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(
            super::first_record_by_job_id_in_and_outcome_by_created_at_desc(
                &mut *tx,
                std::slice::from_ref(&key),
                &key,
            )
            .await?,
            "id",
            &id,
        )?;
        assert!(
            super::first_record_by_job_id_in_and_outcome_by_created_at_desc(&mut *tx, &[], &key)
                .await?
                .is_none()
        );
        Ok(())
    }
}
