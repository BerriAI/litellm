pub(super) async fn records_by_router_name(
    executor: impl sqlx::PgExecutor<'_>,
    router_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/adaptive_router_state/queries/records_by_router_name.sql",
        router_name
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
    async fn adaptive_router_state_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_AdaptiveRouterState" ("router_name", "request_type", "model_name", "alpha", "beta")
                VALUES ($1::text, $1::text, $1::text, 2.75, 2.75)
                RETURNING "router_name"::text
            "#, &key).await?;
        projected_record(
            super::records_by_router_name(&mut *tx, &key).await?,
            "router_name",
            &id,
        )?;
        assert!(
            super::records_by_router_name(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        Ok(())
    }
}
