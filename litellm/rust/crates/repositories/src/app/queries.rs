pub(super) async fn record_by_app_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app/queries/record_by_app_id.sql", app_id)
            .fetch_optional(executor)
            .await?,
    )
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
    async fn app_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_AppTable" ("app_id", "alias", "created_by", "updated_by")
                VALUES ($1::text, $1::text, $1::text, $1::text)
                RETURNING "app_id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(
            super::record_by_app_id(&mut *tx, &key).await?,
            "app_id",
            &id,
        )?;
        assert!(
            super::record_by_app_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
