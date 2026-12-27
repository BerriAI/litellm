pub(super) async fn records_by_api_key_and_date(
    executor: impl sqlx::PgExecutor<'_>,
    api_key: &str,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_team_spend/queries/records_by_api_key_and_date.sql",
        api_key,
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn upsert_daily_team(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_team_spend/queries/upsert_daily_team.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn upsert_daily_team_wide(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_team_spend/queries/upsert_daily_team_wide.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn team_keys_in_window(
    executor: impl sqlx::PgExecutor<'_>,
    teams: &[String],
    first: &str,
    last: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_team_spend/queries/team_keys_in_window.sql",
        teams,
        first,
        last,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_deployment_day(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    api_key: &str,
    model: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_team_spend/queries/delete_deployment_day.sql",
        day,
        api_key,
        model
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn prune_unpriced_deployments(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    api_key: &str,
    cutoff: chrono::DateTime<chrono::Utc>,
    model_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_team_spend/queries/prune_unpriced_deployments.sql",
        day,
        api_key,
        cutoff,
        model_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn insert_deployment_charges(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    api_key: &str,
    model: &str,
    charges: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_team_spend/queries/insert_deployment_charges.sql",
        day,
        api_key,
        model,
        sqlx::types::Json(charges) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn upsert_deployment_charges(
    executor: impl sqlx::PgExecutor<'_>,
    day: &str,
    api_key: &str,
    model: &str,
    charges: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/daily_team_spend/queries/upsert_deployment_charges.sql",
        day,
        api_key,
        model,
        sqlx::types::Json(charges) as _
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
    async fn daily_team_spend_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_DailyTeamSpend" ("id", "date", "api_key", "updated_at")
                VALUES ($1::text, $1::text, $1::text, TIMESTAMP '2026-01-02 10:11:12.345')
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(
            super::records_by_api_key_and_date(&mut *tx, &key, &key, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_api_key_and_date(&mut *tx, "missing", &key, &key)
                .await?
                .is_empty()
        );
        Ok(())
    }
}
