pub(super) async fn first_record_by_file_purpose_and_batch_processed(
    executor: impl sqlx::PgExecutor<'_>,
    file_purpose: &str,
    batch_processed: bool,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_file_purpose_and_batch_processed.sql",
        file_purpose,
        batch_processed
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_model_object_id_and_file_purpose(
    executor: impl sqlx::PgExecutor<'_>,
    model_object_id: &str,
    file_purpose: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_model_object_id_and_file_purpose.sql",
        model_object_id,
        file_purpose
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_unified_object_id_and_file_purpose(
    executor: impl sqlx::PgExecutor<'_>,
    unified_object_id: &str,
    file_purpose: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_unified_object_id_and_file_purpose.sql",
        unified_object_id,
        file_purpose
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_status_in_and_file_purpose_by_created_at_asc_take(
    executor: impl sqlx::PgExecutor<'_>,
    status_in: &[String],
    file_purpose: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/managed_object/queries/records_by_status_in_and_file_purpose_by_created_at_asc_take.sql", status_in, file_purpose, take).fetch_all(executor).await?)
}

pub(super) async fn records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(
    executor: impl sqlx::PgExecutor<'_>,
    file_purpose: &str,
    batch_processed: bool,
    status_not_in: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/managed_object/queries/records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take.sql", file_purpose, batch_processed, status_not_in, take).fetch_all(executor).await?)
}

pub(super) async fn first_record_by_unified_object_id(
    executor: impl sqlx::PgExecutor<'_>,
    unified_object_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_unified_object_id.sql",
        unified_object_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_file_purpose_and_created_by_in(
    executor: impl sqlx::PgExecutor<'_>,
    file_purpose: &str,
    created_by_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/records_by_file_purpose_and_created_by_in.sql",
        file_purpose,
        created_by_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_model_object_id(
    executor: impl sqlx::PgExecutor<'_>,
    model_object_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/record_by_model_object_id.sql",
        model_object_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_model_object_id(
    executor: impl sqlx::PgExecutor<'_>,
    model_object_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_model_object_id.sql",
        model_object_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn set_batch_status_if_unprocessed(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    batch_processed: bool,
    new_batch_processed: bool,
    status: Option<&str>,
    file_object: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/set_batch_status_if_unprocessed.sql",
        id_value,
        batch_processed,
        new_batch_processed,
        status,
        sqlx::types::Json(file_object) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_status_and_file_object_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    status: Option<&str>,
    file_object: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/update_status_and_file_object_by_id.sql",
        id_value,
        status,
        sqlx::types::Json(file_object) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_rows_status_by_id_and_status_in(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    status_in: &[String],
    status: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/update_rows_status_by_id_and_status_in.sql",
        id_value,
        status_in,
        status
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_rows_model_object_id_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    model_object_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/update_rows_model_object_id_by_id.sql",
        id_value,
        model_object_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_rows_status_by_id_and_status(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
    status: Option<&str>,
    new_status: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/update_rows_status_by_id_and_status.sql",
        id_value,
        status,
        new_status
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_rows_status_by_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    id_in: &[String],
    status: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/update_rows_status_by_id_in.sql",
        id_in,
        status
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_container_owner(
    executor: impl sqlx::PgExecutor<'_>,
    model_object_id: &str,
    unified_object_id: &str,
    file_object: &serde_json::value::RawValue,
    updated_by: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/update_container_owner.sql",
        model_object_id,
        unified_object_id,
        sqlx::types::Json(file_object) as _,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_file_object(
    executor: impl sqlx::PgExecutor<'_>,
    unified_object_id: &str,
    file_object: &serde_json::value::RawValue,
    updated_by: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/update_file_object.sql",
        unified_object_id,
        sqlx::types::Json(file_object) as _,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn touch_object(
    executor: impl sqlx::PgExecutor<'_>,
    unified_object_id: &str,
    updated_by: Option<&str>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/touch_object.sql",
        unified_object_id,
        updated_by
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn expire_stale_responses(
    executor: impl sqlx::PgExecutor<'_>,
    cutoff: chrono::DateTime<chrono::Utc>,
    batch_size: i64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/expire_stale_responses.sql",
        cutoff,
        batch_size
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn batch_cursor(
    executor: impl sqlx::PgExecutor<'_>,
    all_owners: bool,
    creator: Option<&str>,
    team: Option<&str>,
    cursor: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/batch_cursor.sql",
        all_owners,
        creator,
        team,
        cursor
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn visible_batch_page(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::VisibleBatchPageParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::VisibleBatchPageParams {
        all_owners,
        creator,
        team,
        cursor,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/visible_batch_page.sql",
        all_owners,
        creator,
        team,
        cursor,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn first_by_either_object_id(
    executor: impl sqlx::PgExecutor<'_>,
    object_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_by_either_object_id.sql",
        object_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn refresh_stored_object(
    executor: impl sqlx::PgExecutor<'_>,
    unified_object_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/refresh_stored_object.sql",
        unified_object_id,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn store_object(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/store_object.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn track_background_response(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/track_background_response.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn legacy_polling_batches(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::LegacyPollingBatchesParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::LegacyPollingBatchesParams {
        excluded_statuses,
        prefix,
        through,
        since,
        after_time,
        after_id,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/legacy_polling_batches.sql",
        excluded_statuses,
        prefix,
        through,
        since,
        after_time,
        after_id,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn legacy_expire_unfinished_batch(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
    terminal: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/legacy_expire_unfinished_batch.sql",
        record_id,
        updated_at,
        terminal
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn legacy_finalize_unbilled_batch(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
    status: &str,
    file_object: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/legacy_finalize_unbilled_batch.sql",
        record_id,
        updated_at,
        status,
        file_object
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn legacy_retire_batch(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/legacy_retire_batch.sql",
        record_id,
        updated_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn polling_batches(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::PollingBatchesParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::PollingBatchesParams {
        excluded_statuses,
        prefix,
        through,
        since,
        after_time,
        after_id,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/polling_batches.sql",
        excluded_statuses,
        prefix,
        through,
        since,
        after_time,
        after_id,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn expire_unfinished_batch(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    terminal: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/expire_unfinished_batch.sql",
        record_id,
        terminal
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn finalize_unbilled_batch(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
    status: &str,
    file_object: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/finalize_unbilled_batch.sql",
        record_id,
        status,
        file_object
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn retire_batch(
    executor: impl sqlx::PgExecutor<'_>,
    record_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/managed_object/queries/retire_batch.sql", record_id)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn advance_batch_if_unchanged(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::AdvanceBatchIfUnchangedParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::AdvanceBatchIfUnchangedParams {
        batch_id,
        expected_status,
        before,
        file_object,
        status,
        updated_by,
    } = input;
    Ok(sqlx::query_file!(
        "src/managed_object/queries/advance_batch_if_unchanged.sql",
        batch_id,
        expected_status,
        before,
        sqlx::types::Json(file_object) as _,
        status,
        updated_by
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn insert_container(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/insert_container.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn repoint_object_owner(
    executor: impl sqlx::PgExecutor<'_>,
    previous_owner: &str,
    new_owner: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/repoint_object_owner.sql",
        previous_owner,
        new_owner
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn object_cursor(
    executor: impl sqlx::PgExecutor<'_>,
    all_owners: bool,
    creator: Option<&str>,
    team: Option<&str>,
    cursor: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/object_cursor.sql",
        all_owners,
        creator,
        team,
        cursor
    )
    .fetch_optional(executor)
    .await?)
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
        "src/managed_object/queries/passthrough_page.sql",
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

pub(super) async fn retire_completed_batch(
    executor: impl sqlx::PgExecutor<'_>,
    batch_id: &str,
    status: Option<&str>,
    file_object: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/retire_completed_batch.sql",
        batch_id,
        status,
        file_object,
        updated_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn save_batch_response(
    executor: impl sqlx::PgExecutor<'_>,
    batch_id: &str,
    status: Option<&str>,
    file_object: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/managed_object/queries/save_batch_response.sql",
        batch_id,
        status,
        file_object,
        updated_at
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
    async fn managed_object_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_ManagedObjectTable" (
                        "id", "unified_object_id", "model_object_id", "file_object",
                        "file_purpose", "status", "batch_processed", "created_by",
                        "updated_at"
                    )
                VALUES (
                        $1::text, $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb,
                        $1::text, $1::text, true, $1::text,
                        TIMESTAMP '2026-01-02 10:11:12.345'
                    )
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::first_record_by_file_purpose_and_batch_processed(&mut *tx, &key, true).await?,
            "id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["file_object"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::first_record_by_file_purpose_and_batch_processed(&mut *tx, "missing", true)
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_model_object_id_and_file_purpose(&mut *tx, &key, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::first_record_by_model_object_id_and_file_purpose(&mut *tx, "missing", &key)
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_unified_object_id_and_file_purpose(&mut *tx, &key, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::first_record_by_unified_object_id_and_file_purpose(&mut *tx, "missing", &key)
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_status_in_and_file_purpose_by_created_at_asc_take(
                &mut *tx,
                std::slice::from_ref(&key),
                &key,
                100000,
            )
            .await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_status_in_and_file_purpose_by_created_at_asc_take(
                &mut *tx,
                &[],
                &key,
                100000
            )
            .await?
            .is_empty()
        );
        projected_record(super::records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(&mut *tx, &key, true, &[], 100000).await?, "id", &id)?;
        assert!(super::records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(&mut *tx, "missing", true, &[], 100000).await?.is_empty());
        projected_record(
            super::first_record_by_unified_object_id(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::first_record_by_unified_object_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_file_purpose_and_created_by_in(
                &mut *tx,
                &key,
                std::slice::from_ref(&key),
            )
            .await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_file_purpose_and_created_by_in(
                &mut *tx,
                "missing",
                std::slice::from_ref(&key)
            )
            .await?
            .is_empty()
        );
        projected_record(
            super::record_by_model_object_id(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::record_by_model_object_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::first_record_by_model_object_id(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        Ok(())
    }
}
