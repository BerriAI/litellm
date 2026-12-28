//! Reads what the proxy's MCP registry takes from the stored MCP servers.

use sqlx::PgExecutor;

use litellm_db::Error;

pub(super) async fn any_server_forwards_headers(
    executor: impl PgExecutor<'_>,
) -> Result<bool, Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/any_server_forwards_headers.sql")
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/record_by_server_id.sql", server_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_server_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    server_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/records_by_server_id_in.sql",
        server_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_submitted_at_set_by_submitted_at_desc_take(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/records_by_submitted_at_set_by_submitted_at_desc_take.sql",
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_auth_type_and_oauth2_flow_null(
    executor: impl sqlx::PgExecutor<'_>,
    auth_type: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/records_by_auth_type_and_oauth2_flow_null.sql",
        auth_type
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_updated_by_and_auth_type_in(
    executor: impl sqlx::PgExecutor<'_>,
    updated_by: &str,
    auth_type_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/records_by_updated_by_and_auth_type_in.sql",
        updated_by,
        auth_type_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn first_record_by_auth_type(
    executor: impl sqlx::PgExecutor<'_>,
    auth_type: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/first_record_by_auth_type.sql",
        auth_type
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn assign_missing_oauth_flow(
    executor: impl sqlx::PgExecutor<'_>,
    server_id_in: &[String],
    oauth2_flow: Option<&str>,
    updated_by: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_server/queries/assign_missing_oauth_flow.sql",
        server_id_in,
        oauth2_flow,
        updated_by
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn set_issuer(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    issuer: Option<&str>,
    updated_by: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/set_issuer.sql",
        server_id,
        issuer,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn stored_profiles(
    executor: impl sqlx::PgExecutor<'_>,
    server_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/stored_profiles.sql", server_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn account_profile_columns(
    executor: impl sqlx::PgExecutor<'_>,
    server_ids: &[String],
) -> Result<Vec<(String, String)>, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_server/queries/account_profile_columns.sql",
        server_ids
    )
    .fetch_all(executor)
    .await?
    .into_iter()
    .map(|row| (row.server_id, row.stored))
    .collect())
}

pub(super) async fn stored_server_ids(
    executor: impl sqlx::PgExecutor<'_>,
    server_ids: &[String],
) -> Result<Vec<String>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/stored_server_ids.sql", server_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn policy_fingerprint(
    executor: impl sqlx::PgExecutor<'_>,
    key_hash: Option<&str>,
    user_id: Option<&str>,
    pinned_team_id: Option<&str>,
    pinned_org_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/policy_fingerprint.sql",
        key_hash,
        user_id,
        pinned_team_id,
        pinned_org_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn matching_identifiers(
    executor: impl sqlx::PgExecutor<'_>,
    identifiers: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/matching_identifiers.sql",
        identifiers
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn servers_for_groups(
    executor: impl sqlx::PgExecutor<'_>,
    groups: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/servers_for_groups.sql", groups)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_auth_profiles(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/lock_auth_profiles.sql", server_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn save_auth_profiles(
    executor: impl sqlx::PgExecutor<'_>,
    profiles: &serde_json::value::RawValue,
    server_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_server/queries/save_auth_profiles.sql",
        sqlx::types::Json(profiles) as _,
        server_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn saved_servers(
    executor: impl sqlx::PgExecutor<'_>,
    draft: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/saved_servers.sql", draft)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn servers_by_status(
    executor: impl sqlx::PgExecutor<'_>,
    status: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/servers_by_status.sql", status)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn servers_by_submitter(
    executor: impl sqlx::PgExecutor<'_>,
    submitted_by: &str,
    status: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/servers_by_submitter.sql",
        submitted_by,
        status
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn recent_draft(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    status: &str,
    cutoff: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/recent_draft.sql",
        server_id,
        status,
        cutoff
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn change_server(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/change_server.sql",
        server_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn remove_server(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/remove_server.sql", server_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn lock_server(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/mcp_server/queries/lock_server.sql", server_id)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn lock_server_identifier(
    executor: impl sqlx::PgExecutor<'_>,
    lock_id: i64,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/mcp_server/queries/lock_server_identifier.sql", lock_id)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn identifier_conflict(
    executor: impl sqlx::PgExecutor<'_>,
    draft: &str,
    exclude: Option<&str>,
    identifier: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/identifier_conflict.sql",
        draft,
        exclude,
        identifier
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn change_matching_revision(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
    changes: &serde_json::value::RawValue,
    expected_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_server/queries/change_matching_revision.sql",
        server_id,
        sqlx::types::Json(changes) as _,
        expected_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn create_server(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/create_server.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn runtime_servers(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server/queries/runtime_servers.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn granted_identifiers(
    executor: impl sqlx::PgExecutor<'_>,
    identifiers: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/granted_identifiers.sql",
        identifiers
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn saved_server_names(
    executor: impl sqlx::PgExecutor<'_>,
    leaving_out: &str,
    draft: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/saved_server_names.sql",
        leaving_out,
        draft
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn servers_with_accounts(
    executor: impl sqlx::PgExecutor<'_>,
    server_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server/queries/servers_with_accounts.sql",
        server_ids
    )
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::PgPool;

    use super::any_server_forwards_headers;
    use crate::test_support::database_pool;

    #[rstest]
    #[case::no_server(None, false)]
    #[case::a_server_forwarding_no_header(Some("{}"), false)]
    #[case::a_server_forwarding_only_the_authorization(Some("{Authorization}"), false)]
    #[case::a_server_forwarding_a_header(Some("{authorization,x-github-pat}"), true)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_stored_server_forwards_headers_only_through_a_name_besides_the_authorization(
        #[case] extra_headers: Option<&'static str>,
        #[case] forwards: bool,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        sqlx::query(r#"DELETE FROM "LiteLLM_MCPServerTable""#)
            .execute(&mut *tx)
            .await?;
        if let Some(extra_headers) = extra_headers {
            #[expect(
                clippy::disallowed_methods,
                reason = "Fixture statements are outside the compile-checked query set"
            )]
            sqlx::query(
                r#"INSERT INTO "LiteLLM_MCPServerTable" (server_id, transport, mcp_access_groups, extra_headers) VALUES ('s', 'http', '{}', $1::text[])"#,
            )
            .bind(extra_headers)
            .execute(&mut *tx)
            .await?;
        }

        assert_eq!(any_server_forwards_headers(&mut *tx).await?, forwards);
        Ok(())
    }
}

#[cfg(test)]
mod record_reads {
    use crate::test_support::{database_pool, projected_record, seed_record};
    use rstest::rstest;
    use sqlx::PgPool;
    use std::error::Error;

    #[rstest]
    #[case::never_set(None)]
    #[case::json_null(Some("null"))]
    #[case::cleared(Some("[]"))]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_saved_server_shadows_yaml_even_without_an_account_list(
        #[case] column: Option<&'static str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let id = uuid::Uuid::new_v4().to_string();
        #[expect(clippy::disallowed_methods, reason = "Test fixture for nullable account lists")]
        sqlx::query(
            r#"INSERT INTO "LiteLLM_MCPServerTable" (server_id, additional_auth) VALUES ($1, $2::jsonb)"#,
        )
        .bind(&id)
        .bind(column)
        .execute(&mut *tx)
        .await?;

        let ids = [id.clone(), "missing".to_owned(), id.clone()];
        assert_eq!(
            super::stored_server_ids(&mut *tx, &ids).await?,
            std::slice::from_ref(&id)
        );
        let columns = super::account_profile_columns(&mut *tx, &ids).await?;
        match column {
            None => assert!(columns.is_empty()),
            Some(value) => assert_eq!(columns, [(id.clone(), value.to_owned())]),
        }
        let loaded = super::stored_profiles(&mut *tx, &ids).await?;
        if column == Some("[]") {
            let row = projected_record(loaded, "server_id", &id)?;
            assert_eq!(row["auth_profiles"], serde_json::json!([]));
        } else {
            assert!(loaded.is_empty());
        }
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn mcp_server_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_MCPServerTable" (
                        "server_id", "auth_type", "credentials", "updated_by",
                        "submitted_at"
                    )
                VALUES (
                        $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, $1::text,
                        TIMESTAMP '2026-01-02 10:11:12.345'
                    )
                RETURNING "server_id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(super::records(&mut *tx).await?, "server_id", &id)?;
        let data: serde_json::Value = serde_json::from_str(
            row["credentials"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        projected_record(
            super::record_by_server_id(&mut *tx, &key).await?,
            "server_id",
            &id,
        )?;
        assert!(
            super::record_by_server_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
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
        projected_record(
            super::records_by_submitted_at_set_by_submitted_at_desc_take(&mut *tx, 100000).await?,
            "server_id",
            &id,
        )?;
        projected_record(
            super::records_by_auth_type_and_oauth2_flow_null(&mut *tx, &key).await?,
            "server_id",
            &id,
        )?;
        assert!(
            super::records_by_auth_type_and_oauth2_flow_null(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_updated_by_and_auth_type_in(
                &mut *tx,
                &key,
                std::slice::from_ref(&key),
            )
            .await?,
            "server_id",
            &id,
        )?;
        assert!(
            super::records_by_updated_by_and_auth_type_in(
                &mut *tx,
                "missing",
                std::slice::from_ref(&key)
            )
            .await?
            .is_empty()
        );
        projected_record(
            super::first_record_by_auth_type(&mut *tx, &key).await?,
            "server_id",
            &id,
        )?;
        assert!(
            super::first_record_by_auth_type(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
