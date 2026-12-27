pub(super) async fn record_by_guardrail_id(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/record_by_guardrail_id.sql",
        guardrail_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_guardrail_name(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/record_by_guardrail_name.sql",
        guardrail_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_status_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    status: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/records_by_status_by_created_at_desc.sql",
        status
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/guardrail/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_guardrail_name_in_and_status(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_name_in: &[String],
    status: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/records_by_guardrail_name_in_and_status.sql",
        guardrail_name_in,
        status
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_by_guardrail_id(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/delete_by_guardrail_id.sql",
        guardrail_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_rows_litellm_params_by_guardrail_id_and_updated_at(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
    litellm_params: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/guardrail/queries/update_rows_litellm_params_by_guardrail_id_and_updated_at.sql",
        guardrail_id,
        updated_at,
        sqlx::types::Json(litellm_params) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn first_record_by_guardrail_name_and_status(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_name: &str,
    status: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/first_record_by_guardrail_name_and_status.sql",
        guardrail_name,
        status
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_guardrail(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/insert_guardrail.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn review_submission(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/review_submission.sql",
        guardrail_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn review_if_pending(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
    changes: &serde_json::value::RawValue,
    expected: chrono::DateTime<chrono::Utc>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/review_if_pending.sql",
        guardrail_id,
        sqlx::types::Json(changes) as _,
        expected
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn team_submissions(
    executor: impl sqlx::PgExecutor<'_>,
    teams: Option<&[String]>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/guardrail/queries/team_submissions.sql", teams)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn save_if_older(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
    changes: &serde_json::value::RawValue,
    expected: chrono::DateTime<chrono::Utc>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/save_if_older.sql",
        guardrail_id,
        sqlx::types::Json(changes) as _,
        expected
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn save_if_current(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
    changes: &serde_json::value::RawValue,
    expected: chrono::DateTime<chrono::Utc>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/save_if_current.sql",
        guardrail_id,
        sqlx::types::Json(changes) as _,
        expected
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn save_version(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/save_version.sql",
        guardrail_id,
        sqlx::types::Json(changes) as _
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
    async fn guardrail_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_GuardrailsTable" (
                        "guardrail_id", "guardrail_name", "litellm_params", "updated_at",
                        "status"
                    )
                VALUES (
                        $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, TIMESTAMP '2026-01-02 10:11:12.345',
                        $1::text
                    )
                RETURNING "guardrail_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_guardrail_id(&mut *tx, &key).await?,
            "guardrail_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["litellm_params"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_guardrail_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::record_by_guardrail_name(&mut *tx, &key).await?,
            "guardrail_id",
            &id,
        )?;
        assert!(
            super::record_by_guardrail_name(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_status_by_created_at_desc(&mut *tx, &key).await?,
            "guardrail_id",
            &id,
        )?;
        assert!(
            super::records_by_status_by_created_at_desc(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(super::records(&mut *tx).await?, "guardrail_id", &id)?;
        projected_record(
            super::records_by_guardrail_name_in_and_status(
                &mut *tx,
                std::slice::from_ref(&key),
                &key,
            )
            .await?,
            "guardrail_id",
            &id,
        )?;
        assert!(
            super::records_by_guardrail_name_in_and_status(&mut *tx, &[], &key)
                .await?
                .is_empty()
        );
        Ok(())
    }
}
