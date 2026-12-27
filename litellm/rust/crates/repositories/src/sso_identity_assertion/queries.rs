pub(super) async fn record_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/sso_identity_assertion/queries/record_by_user_id.sql",
        user_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/sso_identity_assertion/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn upsert_user_id_and_assertion_b64(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    assertion_b64: &str,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/sso_identity_assertion/queries/upsert_user_id_and_assertion_b64.sql",
        user_id,
        assertion_b64
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn update_assertion_b64_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    assertion_b64: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/sso_identity_assertion/queries/update_assertion_b64_by_user_id.sql",
        user_id,
        assertion_b64
    )
    .fetch_optional(executor)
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
    async fn sso_identity_assertion_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_SSOIdentityAssertion" ("user_id", "assertion_b64")
                VALUES ($1::text, $1::text)
                RETURNING "user_id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(
            super::record_by_user_id(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::record_by_user_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(super::records(&mut *tx).await?, "user_id", &id)?;
        Ok(())
    }
}
