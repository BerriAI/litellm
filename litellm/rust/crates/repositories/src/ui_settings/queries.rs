//! Reads the `LiteLLM_UISettings` row.

use sqlx::PgExecutor;

use litellm_db::Error;

use crate::RawJson;

/// The `ui_settings` column of the row with id `ui_settings`, or `None` when there is no such row.
pub(super) async fn find_ui_settings(
    executor: impl PgExecutor<'_>,
) -> Result<Option<RawJson>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/ui_settings/queries/find_ui_settings.sql")
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/ui_settings/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn upsert_id_and_ui_settings_with_replacement(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    ui_settings: &serde_json::value::RawValue,
    new_ui_settings: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/ui_settings/queries/upsert_id_and_ui_settings_with_replacement.sql",
        id_value,
        sqlx::types::Json(ui_settings) as _,
        sqlx::types::Json(new_ui_settings) as _
    )
    .fetch_one(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::find_ui_settings;
    use crate::test_support::database_pool;

    async fn clear_ui_settings(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture cleanup is outside the compile-checked query set"
        )]
        let result = sqlx::query(r#"DELETE FROM "LiteLLM_UISettings""#)
            .execute(&mut **tx)
            .await;
        result.map(|_| ())
    }

    async fn insert_ui_settings(
        tx: &mut Transaction<'_, Postgres>,
        id: &str,
        ui_settings: &str,
    ) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"INSERT INTO "LiteLLM_UISettings" (id, ui_settings, updated_at) VALUES ($1, $2::jsonb, NOW())"#,
        )
        .bind(id)
        .bind(ui_settings)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[case::object(r#"{"forward_client_headers_to_llm_api": true}"#)]
    #[case::json_text_saved_as_a_string(r#""{\"forward_client_headers_to_llm_api\": true}""#)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_the_ui_settings_row_as_stored(
        #[case] stored: &str,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_ui_settings(&mut tx).await?;
        insert_ui_settings(&mut tx, "other_row", r#"{"disable_custom_api_keys": true}"#).await?;
        insert_ui_settings(&mut tx, "ui_settings", stored).await?;

        let found = find_ui_settings(&mut *tx).await?;

        assert_eq!(found.as_ref().map(|value| value.get()), Some(stored));
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn missing_row_reads_as_none(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_ui_settings(&mut tx).await?;
        insert_ui_settings(&mut tx, "other_row", r#"{"disable_custom_api_keys": true}"#).await?;

        assert_eq!(find_ui_settings(&mut *tx).await?, None);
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
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn ui_settings_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_UISettings" ("id", "ui_settings", "updated_at")
                VALUES ($1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, TIMESTAMP '2026-01-02 10:11:12.345')
                RETURNING "id"::text
            "#, &key).await?;
        let row = projected_record(super::record_by_id(&mut *tx, &key).await?, "id", &id)?;
        let data: serde_json::Value = serde_json::from_str(
            row["ui_settings"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(super::record_by_id(&mut *tx, "missing").await?.is_none());
        Ok(())
    }
}
