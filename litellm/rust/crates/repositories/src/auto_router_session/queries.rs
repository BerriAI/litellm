pub(super) async fn first_record_by_api_key_and_session_id_by_last_turn_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    api_key: &str,
    session_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/auto_router_session/queries/first_record_by_api_key_and_session_id_by_last_turn_at_desc.sql", api_key, session_id).fetch_optional(executor).await?)
}

pub(super) async fn record_turn(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::RecordTurnParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::RecordTurnParams {
        api_key,
        session_id,
        router_name,
        router_type,
        model,
        turn_at,
        total_tokens,
        spend,
        saved_spend,
        classifier_cost,
        covered,
        cache_hit,
        cache_ttl_seconds,
        cache_touched,
        tier,
        baseline_model,
        savings_estimated_turns,
        savings_estimated_actual_spend,
        savings_estimated_saved_spend,
        user_id,
        token_counts_recorded,
    } = input;
    Ok(sqlx::query_file!(
        "src/auto_router_session/queries/record_turn.sql",
        api_key,
        session_id,
        router_name,
        router_type,
        model,
        turn_at,
        total_tokens,
        spend,
        saved_spend,
        classifier_cost,
        covered,
        cache_hit,
        cache_ttl_seconds,
        cache_touched,
        tier,
        baseline_model,
        savings_estimated_turns,
        savings_estimated_actual_spend,
        savings_estimated_saved_spend,
        user_id,
        token_counts_recorded
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn record_user_turn(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::RecordUserTurnParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::RecordUserTurnParams {
        api_key,
        session_id,
        router_name,
        router_type,
        model,
        turn_at,
        total_tokens,
        spend,
        saved_spend,
        classifier_cost,
        covered,
        cache_hit,
        cache_ttl_seconds,
        cache_touched,
        tier,
        baseline_model,
        savings_estimated_turns,
        savings_estimated_actual_spend,
        savings_estimated_saved_spend,
        user_id,
        token_counts_recorded,
    } = input;
    Ok(sqlx::query_file!(
        "src/auto_router_session/queries/record_user_turn.sql",
        api_key,
        session_id,
        router_name,
        router_type,
        model,
        turn_at,
        total_tokens,
        spend,
        saved_spend,
        classifier_cost,
        covered,
        cache_hit,
        cache_ttl_seconds,
        cache_touched,
        tier,
        baseline_model,
        savings_estimated_turns,
        savings_estimated_actual_spend,
        savings_estimated_saved_spend,
        user_id,
        token_counts_recorded
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn benchmarks(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::BenchmarksParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::BenchmarksParams {
        start,
        end,
        api_key,
        user_id,
        first_day,
        last_day,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/auto_router_session/queries/benchmarks.sql",
        start,
        end,
        api_key,
        user_id,
        first_day,
        last_day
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
    async fn auto_router_session_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_AutoRouterSession" (
                        "api_key", "session_id", "router_name", "router_type",
                        "first_turn_at", "last_turn_at", "last_model", "models"
                    )
                VALUES (
                        $1::text, $1::text, $1::text, $1::text,
                        TIMESTAMP '2026-01-02 10:11:12.345', TIMESTAMP '2026-01-02 10:11:12.345', $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb
                    )
                RETURNING "api_key"::text
            "#, &key).await?;
        let row = projected_record(
            super::first_record_by_api_key_and_session_id_by_last_turn_at_desc(
                &mut *tx, &key, &key,
            )
            .await?,
            "api_key",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["models"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::first_record_by_api_key_and_session_id_by_last_turn_at_desc(
                &mut *tx, "missing", &key
            )
            .await?
            .is_none()
        );
        Ok(())
    }
}
