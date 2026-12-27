pub(super) async fn records_by_credential_name(
    executor: impl sqlx::PgExecutor<'_>,
    credential_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_provider_credentials/queries/records_by_credential_name.sql",
        credential_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_provider_credentials/queries/records_by_user_id.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_credential_name_in_and_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    credential_name_in: &[String],
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_provider_credentials/queries/records_by_credential_name_in_and_user_id.sql",
        credential_name_in,
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_rows_by_user_id_and_credential_name_and_provider(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    credential_name: &str,
    provider: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!("src/user_provider_credentials/queries/delete_rows_by_user_id_and_credential_name_and_provider.sql", user_id, credential_name, provider).execute(executor).await?.rows_affected())
}

pub(super) async fn delete_rows_by_user_id_and_credential_name(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    credential_name: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user_provider_credentials/queries/delete_rows_by_user_id_and_credential_name.sql",
        user_id,
        credential_name
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn delete_rows_by_credential_name(
    executor: impl sqlx::PgExecutor<'_>,
    credential_name: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/user_provider_credentials/queries/delete_rows_by_credential_name.sql",
        credential_name
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn upsert_user_credential(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    credential_name: &str,
    provider: &str,
    credential_b64: &str,
    new_credential_b64: &str,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_provider_credentials/queries/upsert_user_credential.sql",
        user_id,
        credential_name,
        provider,
        credential_b64,
        new_credential_b64
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn record_by_user_id_and_credential_name(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    credential_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_provider_credentials/queries/record_by_user_id_and_credential_name.sql",
        user_id,
        credential_name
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
    async fn user_provider_credentials_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_UserProviderCredentials" ("id", "user_id", "credential_name", "provider", "credential_b64")
                VALUES ($1::text, $1::text, $1::text, $1::text, $1::text)
                RETURNING "id"::text
            "#, &key).await?;
        projected_record(
            super::records_by_credential_name(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_credential_name(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(super::records_by_user_id(&mut *tx, &key).await?, "id", &id)?;
        assert!(
            super::records_by_user_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_credential_name_in_and_user_id(
                &mut *tx,
                std::slice::from_ref(&key),
                &key,
            )
            .await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_credential_name_in_and_user_id(&mut *tx, &[], &key)
                .await?
                .is_empty()
        );
        Ok(())
    }
}
