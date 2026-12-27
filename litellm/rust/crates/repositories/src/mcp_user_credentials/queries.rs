pub(super) async fn records_by_user_id_and_server_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/records_by_user_id_and_server_id_in.sql",
        user_id,
        server_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/records_by_server_id.sql",
        server_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_server_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    server_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/records_by_server_id_in.sql",
        server_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_rows_by_user_id_and_server_id_and_credential_b64(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
    credential_b64: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!("src/mcp_user_credentials/queries/delete_rows_by_user_id_and_server_id_and_credential_b64.sql", user_id, server_id, credential_b64).execute(executor).await?.rows_affected())
}

pub(super) async fn replace_credential_if_unchanged(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
    credential_b64: &str,
    new_credential_b64: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_credentials/queries/replace_credential_if_unchanged.sql",
        user_id,
        server_id,
        credential_b64,
        new_credential_b64
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn upsert_user_id_and_server_id_and_credential_b64(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
    credential_b64: &str,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/upsert_user_id_and_server_id_and_credential_b64.sql",
        user_id,
        server_id,
        credential_b64
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn rotate_credential_if_unchanged(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
    credential_b64: &str,
    new_credential_b64: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_credentials/queries/rotate_credential_if_unchanged.sql",
        user_id,
        server_id,
        credential_b64,
        new_credential_b64,
        updated_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn delete_by_user_id_and_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/delete_by_user_id_and_server_id.sql",
        user_id,
        server_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_rows_by_server_id_and_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    user_id_in: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_credentials/queries/delete_rows_by_server_id_and_user_id_in.sql",
        server_id,
        user_id_in
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_credential_b64_by_user_id_and_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
    credential_b64: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/update_credential_b64_by_user_id_and_server_id.sql",
        user_id,
        server_id,
        credential_b64
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_user_id_and_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/record_by_user_id_and_server_id.sql",
        user_id,
        server_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_user_credentials/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/records_by_user_id.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn remove_server_rows(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_credentials/queries/remove_server_rows.sql",
        server_id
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
    async fn mcp_user_credentials_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_MCPUserCredentials" ("id", "user_id", "server_id", "credential_b64")
                VALUES ($1::text, $1::text, $1::text, $1::text)
                RETURNING "id"::text
            "#, &key).await?;
        projected_record(
            super::records_by_user_id_and_server_id_in(&mut *tx, &key, std::slice::from_ref(&key))
                .await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_user_id_and_server_id_in(
                &mut *tx,
                "missing",
                std::slice::from_ref(&key)
            )
            .await?
            .is_empty()
        );
        projected_record(
            super::records_by_server_id(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_server_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_server_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_server_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        Ok(())
    }
}
