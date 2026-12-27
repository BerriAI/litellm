pub(super) async fn first_record_by_unified_file_id(
    executor: impl sqlx::PgExecutor<'_>,
    unified_file_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/first_record_by_unified_file_id.sql",
        unified_file_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_flat_model_file_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    flat_model_file_ids_has: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/first_record_by_flat_model_file_ids_has.sql",
        flat_model_file_ids_has
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_flat_model_file_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    flat_model_file_ids_has: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/records_by_flat_model_file_ids_has.sql",
        flat_model_file_ids_has
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_flat_model_file_ids_has_by_created_at_asc(
    executor: impl sqlx::PgExecutor<'_>,
    flat_model_file_ids_has: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/records_by_flat_model_file_ids_has_by_created_at_asc.sql",
        flat_model_file_ids_has
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_unified_file_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    unified_file_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/records_by_unified_file_id_in.sql",
        unified_file_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_by_unified_file_id(
    executor: impl sqlx::PgExecutor<'_>,
    unified_file_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/delete_by_unified_file_id.sql",
        unified_file_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_rows_by_unified_file_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    unified_file_id_in: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_file/queries/delete_rows_by_unified_file_id_in.sql",
        unified_file_id_in
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn file_cursor(
    executor: impl sqlx::PgExecutor<'_>,
    all_owners: bool,
    creator: Option<&str>,
    team: Option<&str>,
    cursor: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/file_cursor.sql",
        all_owners,
        creator,
        team,
        cursor
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn visible_file_page(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::VisibleFilePageParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::VisibleFilePageParams {
        all_owners,
        creator,
        team,
        model_keys,
        cursor,
        ascending,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/visible_file_page.sql",
        all_owners,
        creator,
        team,
        model_keys,
        cursor,
        ascending,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn by_any_file_id(
    executor: impl sqlx::PgExecutor<'_>,
    spellings: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/managed_file/queries/by_any_file_id.sql", spellings)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn owned_provider_files(
    executor: impl sqlx::PgExecutor<'_>,
    all_owners: bool,
    creator: Option<&str>,
    team: Option<&str>,
    provider_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/owned_provider_files.sql",
        all_owners,
        creator,
        team,
        provider_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn provider_files(
    executor: impl sqlx::PgExecutor<'_>,
    spellings: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/managed_file/queries/provider_files.sql", spellings)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn store_file(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/store_file.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn replace_contents_if_unchanged(
    executor: impl sqlx::PgExecutor<'_>,
    file_id: &str,
    expected: Option<&serde_json::value::RawValue>,
    replacement: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_file/queries/replace_contents_if_unchanged.sql",
        file_id,
        expected.map(sqlx::types::Json) as _,
        sqlx::types::Json(replacement) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn repoint_file_owner(
    executor: impl sqlx::PgExecutor<'_>,
    previous_owner: &str,
    new_owner: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_file/queries/repoint_file_owner.sql",
        previous_owner,
        new_owner
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn passthrough_page(
    executor: impl sqlx::PgExecutor<'_>,
    input: crate::PassthroughPageParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let crate::PassthroughPageParams {
        all_owners,
        creator,
        team,
        provider_marker,
        cursor_time,
        cursor_id,
        ascending,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/passthrough_page.sql",
        all_owners,
        creator,
        team,
        provider_marker,
        cursor_time,
        cursor_id,
        ascending,
        take
    )
    .fetch_all(executor)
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
    async fn managed_file_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_ManagedFileTable" (
                        "id", "unified_file_id", "model_mappings", "flat_model_file_ids",
                        "updated_at"
                    )
                VALUES (
                        $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, ARRAY[$1::text],
                        TIMESTAMP '2026-01-02 10:11:12.345'
                    )
                RETURNING "id"::text
            "#, &key).await?;
        let row = projected_record(
            super::first_record_by_unified_file_id(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["model_mappings"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::first_record_by_unified_file_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_flat_model_file_ids_has(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::first_record_by_flat_model_file_ids_has(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_flat_model_file_ids_has(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        projected_record(
            super::records_by_flat_model_file_ids_has_by_created_at_asc(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        projected_record(
            super::records_by_unified_file_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_unified_file_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        Ok(())
    }
}
