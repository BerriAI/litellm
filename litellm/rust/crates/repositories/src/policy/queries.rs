pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/policy/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn record_by_policy_id(
    executor: impl sqlx::PgExecutor<'_>,
    policy_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/policy/queries/record_by_policy_id.sql", policy_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn first_record_by_policy_name_and_version_status(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
    version_status: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/first_record_by_policy_name_and_version_status.sql",
        policy_name,
        version_status
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_policy_name_by_version_number_desc(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/first_record_by_policy_name_by_version_number_desc.sql",
        policy_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_policy_name_by_version_number_desc(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/records_by_policy_name_by_version_number_desc.sql",
        policy_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_version_status_in_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    version_status_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/records_by_version_status_in_by_created_at_desc.sql",
        version_status_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn update_rows_is_latest_by_policy_name(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
    is_latest: bool,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/policy/queries/update_rows_is_latest_by_policy_name.sql",
        policy_name,
        is_latest
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn delete_rows_by_policy_name(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/policy/queries/delete_rows_by_policy_name.sql",
        policy_name
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn delete_by_policy_id(
    executor: impl sqlx::PgExecutor<'_>,
    policy_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/policy/queries/delete_by_policy_id.sql", policy_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn publish_version(
    executor: impl sqlx::PgExecutor<'_>,
    policy_id: &str,
    version_status: &str,
    published_at: Option<chrono::DateTime<chrono::Utc>>,
    updated_at: chrono::DateTime<chrono::Utc>,
    updated_by: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/publish_version.sql",
        policy_id,
        version_status,
        published_at,
        updated_at,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn retire_versions(
    executor: impl sqlx::PgExecutor<'_>,
    policy_name: &str,
    version_status: &str,
    new_version_status: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
    updated_by: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/policy/queries/retire_versions.sql",
        policy_name,
        version_status,
        new_version_status,
        updated_at,
        updated_by
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn promote_version(
    executor: impl sqlx::PgExecutor<'_>,
    policy_id: &str,
    version_status: &str,
    production_at: Option<chrono::DateTime<chrono::Utc>>,
    updated_at: chrono::DateTime<chrono::Utc>,
    updated_by: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/promote_version.sql",
        policy_id,
        version_status,
        production_at,
        updated_at,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_policy(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/insert_policy.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn policy_versions(
    executor: impl sqlx::PgExecutor<'_>,
    status: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/policy/queries/policy_versions.sql", status)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn edit_policy(
    executor: impl sqlx::PgExecutor<'_>,
    policy_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy/queries/edit_policy.sql",
        policy_id,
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
    async fn policy_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_PolicyTable" ("policy_id", "policy_name", "version_status", "condition")
                VALUES ($1::text, $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "policy_id"::text
            "#, &key).await?;
        let row = projected_record(super::records(&mut *tx).await?, "policy_id", &id)?;
        let data: serde_json::Value =
            serde_json::from_str(row["condition"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        projected_record(
            super::record_by_policy_id(&mut *tx, &key).await?,
            "policy_id",
            &id,
        )?;
        assert!(
            super::record_by_policy_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_policy_name_and_version_status(&mut *tx, &key, &key).await?,
            "policy_id",
            &id,
        )?;
        assert!(
            super::first_record_by_policy_name_and_version_status(&mut *tx, "missing", &key)
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_policy_name_by_version_number_desc(&mut *tx, &key).await?,
            "policy_id",
            &id,
        )?;
        assert!(
            super::first_record_by_policy_name_by_version_number_desc(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_policy_name_by_version_number_desc(&mut *tx, &key).await?,
            "policy_id",
            &id,
        )?;
        projected_record(
            super::records_by_version_status_in_by_created_at_desc(
                &mut *tx,
                std::slice::from_ref(&key),
            )
            .await?,
            "policy_id",
            &id,
        )?;
        assert!(
            super::records_by_version_status_in_by_created_at_desc(&mut *tx, &[])
                .await?
                .is_empty()
        );
        Ok(())
    }
}
