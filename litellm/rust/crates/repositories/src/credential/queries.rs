//! Reads and writes `LiteLLM_CredentialsTable`, the named credentials models refer to by `litellm_credential_name`.

use serde::Serialize;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use super::repository::StoredCredential;
use crate::RawJson;

/// One `LiteLLM_CredentialsTable` row. `credential_values` is exactly as stored, so each value is still
/// encrypted.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct Credential {
    pub credential_name: String,
    pub display_name: Option<String>,
    pub credential_values: RawJson,
    pub credential_info: Option<RawJson>,
}

/// Every row, in no particular order.
pub(super) async fn find_credentials(
    executor: impl PgExecutor<'_>,
) -> Result<Vec<Credential>, Error> {
    Ok(
        sqlx::query_file_as!(Credential, "src/credential/queries/find_credentials.sql")
            .fetch_all(executor)
            .await?,
    )
}

/// The credential named exactly `credential_name`, or `None` when no row has that name.
pub(super) async fn find_credential(
    executor: impl PgExecutor<'_>,
    credential_name: &str,
) -> Result<Option<Credential>, Error> {
    Ok(sqlx::query_file_as!(
        Credential,
        "src/credential/queries/find_credential.sql",
        credential_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_credential(
    executor: impl PgExecutor<'_>,
    credential: &StoredCredential,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/credential/queries/insert_credential.sql",
        credential.credential_name,
        credential.display_name,
        Json(&credential.credential_values) as _,
        Json(&credential.credential_info) as _,
        credential.written_by
    )
    .fetch_one(executor)
    .await?;
    Ok(())
}

/// Whether a row had the name of `credential`, which replaces what that row held.
pub(super) async fn update_credential(
    executor: impl PgExecutor<'_>,
    credential: &StoredCredential,
) -> Result<bool, Error> {
    let updated = sqlx::query_file!(
        "src/credential/queries/update_credential.sql",
        credential.credential_name,
        credential.display_name,
        Json(&credential.credential_values) as _,
        Json(&credential.credential_info) as _,
        credential.written_by
    )
    .execute(executor)
    .await?;
    Ok(updated.rows_affected() > 0)
}

/// Whether a row was named `credential_name`.
pub(super) async fn delete_credential(
    executor: impl PgExecutor<'_>,
    credential_name: &str,
) -> Result<bool, Error> {
    let deleted = sqlx::query_file!(
        "src/credential/queries/delete_credential.sql",
        credential_name
    )
    .execute(executor)
    .await?;
    Ok(deleted.rows_affected() > 0)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use serde_json::value::RawValue;
    use sqlx::{Acquire, PgPool, Postgres, Transaction};

    use super::{
        delete_credential, find_credential, find_credentials, insert_credential, update_credential,
    };
    use crate::credential::repository::StoredCredential;
    use crate::test_support::{database_pool, leave_utc};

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
            INSERT INTO "LiteLLM_CredentialsTable" (
                credential_id, credential_name, display_name, credential_values, credential_info, created_by,
                updated_by
            )
            VALUES ('credential-1', 'openai-shared', 'Shared é 鍵', '{"api_key": "encrypted-key"}',
                    '{"custom_llm_provider": "openai"}', 'admin', 'admin'),
                   ('credential-2', 'azure-shared', NULL, '{"api_key": "encrypted-azure", "api_base": "encrypted-base"}',
                    NULL, 'admin', 'admin')
            "#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_every_credential_row(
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
                    credential.display_name.as_deref(),
                    credential.credential_values.get(),
                    credential.credential_info.as_ref().map(|info| info.get()),
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    "azure-shared",
                    None,
                    r#"{"api_key": "encrypted-azure", "api_base": "encrypted-base"}"#,
                    None,
                ),
                (
                    "openai-shared",
                    Some("Shared é 鍵"),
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

    #[rstest]
    #[case::stored("azure-shared", Some("azure-shared"))]
    #[case::other_case("Azure-Shared", None)]
    #[case::pattern_characters("azure%", None)]
    #[case::missing("absent", None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn finds_a_credential_by_its_exact_name(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] name: &str,
        #[case] expected: Option<&str>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_credentials(&mut tx).await?;
        insert_credentials(&mut tx).await?;

        let found = find_credential(&mut *tx, name).await?;

        assert_eq!(
            found
                .map(|credential| credential.credential_name)
                .as_deref(),
            expected
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_credential_reaches_the_host_with_its_json_columns_as_stored(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_credentials(&mut tx).await?;
        insert_credentials(&mut tx).await?;

        let found = find_credential(&mut *tx, "openai-shared").await?;

        assert_eq!(
            serde_json::to_value(found)?,
            serde_json::json!({
                "credential_name": "openai-shared",
                "display_name": "Shared é 鍵",
                "credential_values": {"api_key": "encrypted-key"},
                "credential_info": {"custom_llm_provider": "openai"},
            })
        );
        Ok(())
    }

    fn credential(name: &str, api_key: &str) -> Result<StoredCredential, Box<dyn StdError>> {
        Ok(StoredCredential {
            credential_name: name.to_owned(),
            display_name: Some("Équipe 東京".to_owned()),
            credential_values: RawValue::from_string(format!(r#"{{"api_key": "{api_key}"}}"#))?,
            credential_info: RawValue::from_string(
                r#"{"custom_llm_provider": "openai"}"#.to_owned(),
            )?,
            written_by: "admin".to_owned(),
        })
    }

    async fn rows(tx: &mut Transaction<'_, Postgres>) -> Result<serde_json::Value, sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        let rows: sqlx::types::Json<serde_json::Value> = sqlx::query_scalar(
            r#"
            SELECT COALESCE(jsonb_agg(
                to_jsonb(c) - 'credential_id' - 'created_at' - 'updated_at' || jsonb_build_object(
                    'has_id', c.credential_id <> '',
                    'created_now', c.created_at BETWEEN (NOW() AT TIME ZONE 'UTC') - interval '1 minute'
                        AND (NOW() AT TIME ZONE 'UTC') + interval '1 minute',
                    'updated_now', c.updated_at BETWEEN (NOW() AT TIME ZONE 'UTC') - interval '1 minute'
                        AND (NOW() AT TIME ZONE 'UTC') + interval '1 minute'
                ) ORDER BY c.credential_name
            ), '[]')
            FROM "LiteLLM_CredentialsTable" AS c
            "#,
        )
        .fetch_one(&mut **tx)
        .await?;
        Ok(rows.0)
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_credential_is_stored_once_per_name(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        clear_credentials(&mut tx).await?;

        insert_credential(&mut *tx, &credential("shared", "first")?).await?;
        let mut conflict = tx.begin().await?;
        let error = insert_credential(&mut *conflict, &credential("shared", "second")?)
            .await
            .expect_err("duplicate insert");
        assert_eq!(
            error.failure(),
            Some(litellm_db::DbFailure::UniqueViolation)
        );
        conflict.rollback().await?;
        assert_eq!(
            rows(&mut tx).await?,
            serde_json::json!([{
                "credential_name": "shared",
                "display_name": "Équipe 東京",
                "credential_values": {"api_key": "first"},
                "credential_info": {"custom_llm_provider": "openai"},
                "created_by": "admin",
                "updated_by": "admin",
                "has_id": true,
                "created_now": true,
                "updated_now": true,
            }])
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn an_update_replaces_only_the_named_row_and_keeps_who_created_it(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        clear_credentials(&mut tx).await?;
        insert_credential(&mut *tx, &credential("kept", "kept")?).await?;
        insert_credential(&mut *tx, &credential("shared", "old")?).await?;
        let patch = StoredCredential {
            display_name: None,
            written_by: "editor".to_owned(),
            ..credential("shared", "new")?
        };

        let updated = update_credential(&mut *tx, &patch).await?;
        let missing = update_credential(&mut *tx, &credential("absent", "x")?).await?;

        let stored = rows(&mut tx).await?;
        assert_eq!((updated, missing), (true, false));
        assert_eq!(
            stored[0]["credential_values"],
            serde_json::json!({"api_key": "kept"})
        );
        assert_eq!(
            stored[1]["credential_values"],
            serde_json::json!({"api_key": "new"})
        );
        assert_eq!(stored[1]["display_name"], serde_json::Value::Null);
        assert_eq!(stored[1]["created_by"], "admin");
        assert_eq!(stored[1]["updated_by"], "editor");
        assert_eq!(stored[1]["updated_now"], true);
        assert_eq!(stored.as_array().map(Vec::len), Some(2));
        Ok(())
    }

    #[rstest]
    #[case::stored("azure-shared", true, vec!["openai-shared"])]
    #[case::missing("absent", false, vec!["azure-shared", "openai-shared"])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_delete_removes_the_named_row_and_says_whether_there_was_one(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] name: &str,
        #[case] expected: bool,
        #[case] left: Vec<&str>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_credentials(&mut tx).await?;
        insert_credentials(&mut tx).await?;

        let deleted = delete_credential(&mut *tx, name).await?;

        let mut names: Vec<String> = find_credentials(&mut *tx)
            .await?
            .into_iter()
            .map(|credential| credential.credential_name)
            .collect();
        names.sort();
        assert_eq!(deleted, expected);
        assert_eq!(names, left);
        Ok(())
    }
}
