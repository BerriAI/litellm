pub(super) async fn first_record_by_token_by_deleted_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/first_record_by_token_by_deleted_at_desc.sql",
        token
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_key_id_by_deleted_at_asc(
    executor: impl sqlx::PgExecutor<'_>,
    key_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/first_record_by_key_id_by_deleted_at_asc.sql",
        key_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_token_in(
    executor: impl sqlx::PgExecutor<'_>,
    token_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/records_by_token_in.sql",
        token_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn deleted_digest_details(
    executor: impl sqlx::PgExecutor<'_>,
    digests: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/deleted_digest_details.sql",
        digests
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn archive_keys(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/deleted_verification_token/queries/archive_keys.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn listed_deleted_keys(
    executor: impl sqlx::PgExecutor<'_>,
    filters: &crate::KeyListFilters,
    ordering: &str,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/listed_deleted_keys.sql",
        &filters.session_team,
        filters.user_id.as_deref(),
        filters.organization_id.as_deref(),
        filters.exclude_team_id.as_deref(),
        &filters.admin_team_ids,
        filters.member_team_ids.as_deref(),
        filters.include_created_by_keys,
        filters.user_substring,
        filters.team_id.as_deref(),
        filters.project_id.as_deref(),
        filters.access_group_id.as_deref(),
        filters.agent_id.as_deref(),
        filters.key_hash.as_deref(),
        filters.key_alias.as_deref(),
        filters.alias_substring,
        filters.search.as_deref(),
        filters.expires_filter.as_deref(),
        filters.status.as_deref(),
        filters.checked_at,
        ordering,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn count_listed_deleted_keys(
    executor: impl sqlx::PgExecutor<'_>,
    filters: &crate::KeyListFilters,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/count_listed_deleted_keys.sql",
        &filters.session_team,
        filters.user_id.as_deref(),
        filters.organization_id.as_deref(),
        filters.exclude_team_id.as_deref(),
        &filters.admin_team_ids,
        filters.member_team_ids.as_deref(),
        filters.include_created_by_keys,
        filters.user_substring,
        filters.team_id.as_deref(),
        filters.project_id.as_deref(),
        filters.access_group_id.as_deref(),
        filters.agent_id.as_deref(),
        filters.key_hash.as_deref(),
        filters.key_alias.as_deref(),
        filters.alias_substring,
        filters.search.as_deref(),
        filters.expires_filter.as_deref(),
        filters.status.as_deref(),
        filters.checked_at
    )
    .fetch_one(executor)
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
    async fn deleted_verification_token_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_DeletedVerificationToken" ("key_id", "id", "token", "aliases")
                VALUES ($1::text, $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::first_record_by_token_by_deleted_at_desc(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["aliases"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::first_record_by_token_by_deleted_at_desc(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_key_id_by_deleted_at_asc(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::first_record_by_key_id_by_deleted_at_asc(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_token_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "id",
            &id,
        )?;
        assert!(super::records_by_token_in(&mut *tx, &[]).await?.is_empty());
        Ok(())
    }
}
