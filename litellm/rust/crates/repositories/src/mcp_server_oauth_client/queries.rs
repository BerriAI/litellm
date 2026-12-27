pub(super) async fn record_by_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server_oauth_client/queries/record_by_server_id.sql",
        server_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server_oauth_client/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_server_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    server_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server_oauth_client/queries/records_by_server_id_in.sql",
        server_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn insert_if_absent(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    credentials: Option<&serde_json::value::RawValue>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server_oauth_client/queries/insert_if_absent.sql",
        server_id,
        credentials.map(sqlx::types::Json) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_credentials_by_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    credentials: Option<&serde_json::value::RawValue>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server_oauth_client/queries/update_credentials_by_server_id.sql",
        server_id,
        credentials.map(sqlx::types::Json) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_server_id_and_credentials(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    credentials: Option<&serde_json::value::RawValue>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server_oauth_client/queries/upsert_server_id_and_credentials.sql",
        server_id,
        credentials.map(sqlx::types::Json) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn remove_server_rows(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_server_oauth_client/queries/remove_server_rows.sql",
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
    async fn mcp_server_oauth_client_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_MCPServerOAuthClient" ("server_id", "credentials")
                VALUES ($1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "server_id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::record_by_server_id(&mut *tx, &key).await?,
            "server_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["credentials"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_server_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(super::records(&mut *tx).await?, "server_id", &id)?;
        projected_record(
            super::records_by_server_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "server_id",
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
