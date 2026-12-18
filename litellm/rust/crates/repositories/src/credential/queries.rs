//! Global credentials referenced by models via `litellm_credential_name`.

use sqlx::PgExecutor;

use litellm_db::Error;

use crate::RawJson;

/// One `LiteLLM_CredentialsTable` row. `credential_values` is exactly as stored, so each value is still
/// encrypted.
#[macro_rules_attribute::apply(crate::db_row)]
pub struct Credential {
    pub credential_name: String,
    pub credential_values: RawJson,
    pub credential_info: Option<RawJson>,
}

/// Global credentials, in no particular order.
pub(super) async fn find_credentials(
    executor: impl PgExecutor<'_>,
) -> Result<Vec<Credential>, Error> {
    Ok(
        sqlx::query_file_as!(Credential, "src/credential/queries/find_credentials.sql")
            .fetch_all(executor)
            .await?,
    )
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::find_credentials;
    use crate::test_support::database_pool;

    async fn clear_credentials(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture cleanup is outside the compile-checked query set"
        )]
        let result = sqlx::query(r#"DELETE FROM "LiteLLM_CredentialsTable""#)
            .execute(&mut **tx)
            .await;
        result.map(|_| ())
    }

    async fn insert_credentials(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            WITH owner_user AS (
                INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('bob') ON CONFLICT DO NOTHING
            ), owner_team AS (
                INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES ('red') ON CONFLICT DO NOTHING
            ), owner_budget AS (
                INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by)
                VALUES ('north', 'admin', 'admin') ON CONFLICT DO NOTHING
            ), owner_organization AS (
                INSERT INTO "LiteLLM_OrganizationTable" (
                    organization_id, organization_alias, budget_id, created_by, updated_by
                )
                VALUES ('north', 'North', 'north', 'admin', 'admin') ON CONFLICT DO NOTHING
            )
            INSERT INTO "LiteLLM_CredentialsTable" (
                credential_id, credential_name, credential_values, credential_info, user_id, team_id,
                organization_id, credential_b64, created_by, updated_by
            )
            VALUES ('credential-1', 'openai-shared', '{"api_key": "encrypted-key"}',
                    '{"custom_llm_provider": "openai"}', NULL, NULL, NULL, NULL, 'admin', 'admin'),
                   ('credential-2', 'azure-shared', '{"api_key": "encrypted-azure", "api_base": "encrypted-base"}',
                    NULL, NULL, NULL, NULL, NULL, 'admin', 'admin'),
                   ('credential-3', 'scoped/credential-3', '{}',
                    '{"kind": "exchange", "target": "orders"}', 'bob', NULL, NULL, 'encrypted-user', 'bob', 'bob'),
                   ('credential-4', 'scoped/credential-4', '{}',
                    '{"kind": "exchange", "target": "orders"}', NULL, 'red', NULL, 'encrypted-team', 'alice', 'alice'),
                   ('credential-5', 'scoped/credential-5', '{}', '{"kind": "exchange", "target": "orders"}',
                    NULL, NULL, 'north', 'encrypted-organization', 'alice', 'alice')
            "#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_only_global_credentials(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_credentials(&mut tx).await?;
        insert_credentials(&mut tx).await?;

        let mut found = find_credentials(&mut *tx).await?;
        found.sort_by(|left, right| left.credential_name.cmp(&right.credential_name));

        assert_eq!(
            found
                .iter()
                .map(|credential| (
                    credential.credential_name.as_str(),
                    credential.credential_values.get(),
                    credential.credential_info.as_ref().map(|info| info.get()),
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    "azure-shared",
                    r#"{"api_key": "encrypted-azure", "api_base": "encrypted-base"}"#,
                    None,
                ),
                (
                    "openai-shared",
                    r#"{"api_key": "encrypted-key"}"#,
                    Some(r#"{"custom_llm_provider": "openai"}"#),
                ),
            ]
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn empty_table_reads_as_no_rows(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_credentials(&mut tx).await?;

        assert_eq!(find_credentials(&mut *tx).await?, vec![]);
        Ok(())
    }
}
