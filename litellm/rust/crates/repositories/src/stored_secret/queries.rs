pub(super) async fn available_columns(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/stored_secret/queries/available_columns.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn values_for_rotation(
    executor: impl sqlx::PgExecutor<'_>,
    table: &str,
    column_name: &str,
    marker: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(match (table, column_name) {
        ("LiteLLM_ProxyModelTable", "litellm_params") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_proxy_model_litellm_params.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_CredentialsTable", "credential_values") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_credentials_credential_values.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_Config", "param_value") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_config_param_value.sql")
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_GuardrailsTable", "litellm_params") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_guardrail_litellm_params.sql",
                marker
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_SSOConfig", "sso_settings") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_sso_config_sso_settings.sql")
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_CacheConfig", "cache_settings") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_cache_config_cache_settings.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_ConfigOverrides", "config_value") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_config_overrides_config_value.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_MCPServerTable", "credentials") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_mcp_server_credentials.sql")
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_MCPServerTable", "additional_auth") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_mcp_server_additional_auth.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_MCPServerTable", "static_headers") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_mcp_server_static_headers.sql")
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_MCPServerTable", "env_vars") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_mcp_server_env_vars.sql")
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_MCPServerTable", "env") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_mcp_server_env.sql")
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_MCPServerOAuthClient", "credentials") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_mcp_server_oauth_client_credentials.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_MCPUserCredentials", "credential_b64") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_mcp_user_credentials_credential_b64.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_UserProviderCredentials", "credential_b64") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_user_provider_credentials_credential_b64.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_MCPUserEnvVars", "values_b64") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_mcp_user_env_vars_values_b64.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_SSOIdentityAssertion", "assertion_b64") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_sso_identity_assertion_assertion_b64.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_SearchToolsTable", "litellm_params") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_search_tools_litellm_params.sql"
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_TeamTable", "metadata") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_team_metadata.sql", marker)
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_VerificationToken", "metadata") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_key_lookup_metadata.sql",
                marker
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_UserTable", "metadata") => {
            sqlx::query_file_scalar!("src/stored_secret/queries/read_user_metadata.sql", marker)
                .fetch_all(executor)
                .await?
        }
        ("LiteLLM_DeletedTeamTable", "metadata") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_deleted_team_metadata.sql",
                marker
            )
            .fetch_all(executor)
            .await?
        }
        ("LiteLLM_DeletedVerificationToken", "metadata") => {
            sqlx::query_file_scalar!(
                "src/stored_secret/queries/read_deleted_verification_token_metadata.sql",
                marker
            )
            .fetch_all(executor)
            .await?
        }
        _ => return Err(sqlx::Error::InvalidArgument("Unknown stored secret field".into()).into()),
    })
}

pub(super) async fn replace_unchanged(
    executor: impl sqlx::PgExecutor<'_>,
    table: &str,
    column_name: &str,
    replacement: &str,
    record_id: &str,
    original: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(match (table, column_name) {
        ("LiteLLM_ProxyModelTable", "litellm_params") => sqlx::query_file!(
            "src/stored_secret/queries/replace_proxy_model_litellm_params.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_CredentialsTable", "credential_values") => sqlx::query_file!(
            "src/stored_secret/queries/replace_credentials_credential_values.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_Config", "param_value") => sqlx::query_file!(
            "src/stored_secret/queries/replace_config_param_value.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_GuardrailsTable", "litellm_params") => sqlx::query_file!(
            "src/stored_secret/queries/replace_guardrail_litellm_params.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_SSOConfig", "sso_settings") => sqlx::query_file!(
            "src/stored_secret/queries/replace_sso_config_sso_settings.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_CacheConfig", "cache_settings") => sqlx::query_file!(
            "src/stored_secret/queries/replace_cache_config_cache_settings.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_ConfigOverrides", "config_value") => sqlx::query_file!(
            "src/stored_secret/queries/replace_config_overrides_config_value.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPServerTable", "credentials") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_server_credentials.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPServerTable", "additional_auth") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_server_additional_auth.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPServerTable", "static_headers") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_server_static_headers.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPServerTable", "env_vars") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_server_env_vars.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPServerTable", "env") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_server_env.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPServerOAuthClient", "credentials") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_server_oauth_client_credentials.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPUserCredentials", "credential_b64") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_user_credentials_credential_b64.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_UserProviderCredentials", "credential_b64") => sqlx::query_file!(
            "src/stored_secret/queries/replace_user_provider_credentials_credential_b64.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_MCPUserEnvVars", "values_b64") => sqlx::query_file!(
            "src/stored_secret/queries/replace_mcp_user_env_vars_values_b64.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_SSOIdentityAssertion", "assertion_b64") => sqlx::query_file!(
            "src/stored_secret/queries/replace_sso_identity_assertion_assertion_b64.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_SearchToolsTable", "litellm_params") => sqlx::query_file!(
            "src/stored_secret/queries/replace_search_tools_litellm_params.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_TeamTable", "metadata") => sqlx::query_file!(
            "src/stored_secret/queries/replace_team_metadata.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_VerificationToken", "metadata") => sqlx::query_file!(
            "src/stored_secret/queries/replace_key_lookup_metadata.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_UserTable", "metadata") => sqlx::query_file!(
            "src/stored_secret/queries/replace_user_metadata.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_DeletedTeamTable", "metadata") => sqlx::query_file!(
            "src/stored_secret/queries/replace_deleted_team_metadata.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        ("LiteLLM_DeletedVerificationToken", "metadata") => sqlx::query_file!(
            "src/stored_secret/queries/replace_deleted_verification_token_metadata.sql",
            replacement,
            record_id,
            original
        )
        .execute(executor)
        .await?
        .rows_affected(),
        _ => return Err(sqlx::Error::InvalidArgument("Unknown stored secret field".into()).into()),
    })
}

pub(super) async fn model_table_values(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/stored_secret/queries/model_table_values.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn credentials_values(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/stored_secret/queries/credentials_values.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn mcp_server_values(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/stored_secret/queries/mcp_server_values.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn mcp_user_credentials_values(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/stored_secret/queries/mcp_user_credentials_values.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn mcp_user_env_vars_values(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/stored_secret/queries/mcp_user_env_vars_values.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn search_tools_values(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/stored_secret/queries/search_tools_values.sql")
            .fetch_all(executor)
            .await?,
    )
}
