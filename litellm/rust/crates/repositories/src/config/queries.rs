//! Reads `LiteLLM_Config` rows, one per settings section the proxy stores in the database.

use sqlx::PgExecutor;

use litellm_db::Error;

use crate::RawJson;

/// One `LiteLLM_Config` row. `param_value` is the section exactly as stored, still holding encrypted values,
/// and `None` when the column is SQL `NULL`.
#[macro_rules_attribute::apply(crate::db_row)]
pub struct ConfigParam {
    pub param_name: String,
    pub param_value: Option<RawJson>,
    pub reload_revision: i64,
}

/// The rows for whichever of `param_names` exist, in no particular order.
pub(super) async fn find_config_params(
    executor: impl PgExecutor<'_>,
    param_names: &[String],
) -> Result<Vec<ConfigParam>, Error> {
    Ok(sqlx::query_file_as!(
        ConfigParam,
        "src/config/queries/find_config_params.sql",
        param_names
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_param_name(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/record_by_param_name.sql", param_name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/config/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn first_record_by_param_name(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/first_record_by_param_name.sql",
        param_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_setting(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    param_value: Option<&serde_json::value::RawValue>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/upsert_setting.sql",
        param_name,
        param_value.map(sqlx::types::Json) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn claim_reload_if_unchanged(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    last_run_at: Option<chrono::DateTime<chrono::Utc>>,
    param_value: Option<&serde_json::value::RawValue>,
    new_last_run_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/config/queries/claim_reload_if_unchanged.sql",
        param_name,
        last_run_at,
        param_value.map(sqlx::types::Json) as _,
        new_last_run_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_rows_param_value_by_param_name(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    param_value: Option<&serde_json::value::RawValue>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/config/queries/update_rows_param_value_by_param_name.sql",
        param_name,
        param_value.map(sqlx::types::Json) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn advance_reload_revision(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    last_run_at: Option<chrono::DateTime<chrono::Utc>>,
    reload_revision: i64,
    new_reload_revision: i64,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/advance_reload_revision.sql",
        param_name,
        last_run_at,
        reload_revision,
        new_reload_revision
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn update_rows_last_run_at_by_param_name(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    last_run_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/config/queries/update_rows_last_run_at_by_param_name.sql",
        param_name,
        last_run_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn update_param_value_by_param_name(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    param_value: Option<&serde_json::value::RawValue>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/update_param_value_by_param_name.sql",
        param_name,
        param_value.map(sqlx::types::Json) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_if_absent(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    param_value: Option<&serde_json::value::RawValue>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/insert_if_absent.sql",
        param_name,
        param_value.map(sqlx::types::Json) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_setting_with_replacement(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    param_value: Option<&serde_json::value::RawValue>,
    new_param_value: Option<&serde_json::value::RawValue>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/upsert_setting_with_replacement.sql",
        param_name,
        param_value.map(sqlx::types::Json) as _,
        new_param_value.map(sqlx::types::Json) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn delete_by_param_name(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/delete_by_param_name.sql", param_name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn lock_app_definition(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/lock_app_definition.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn collection_settings(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/collection_settings.sql", param_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn clear_collection_rule(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    rule: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/clear_collection_rule.sql",
        param_name,
        rule
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn save_collection_rule(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    rule: &str,
    enabled: bool,
    capacity: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/save_collection_rule.sql",
        param_name,
        rule,
        enabled,
        capacity
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn merge_collection_settings(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    change: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/merge_collection_settings.sql",
        param_name,
        sqlx::types::Json(change) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn remove_expired_roi_states(
    executor: impl sqlx::PgExecutor<'_>,
    prefix: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/config/queries/remove_expired_roi_states.sql", prefix)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn consume_roi_state(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/consume_roi_state.sql", param_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn acquire_roi_sync(
    executor: impl sqlx::PgExecutor<'_>,
    sync_key: &str,
    initial: &serde_json::value::RawValue,
    interval: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/acquire_roi_sync.sql",
        sync_key,
        sqlx::types::Json(initial) as _,
        interval
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn cancel_roi_sync(
    executor: impl sqlx::PgExecutor<'_>,
    sync_key: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/config/queries/cancel_roi_sync.sql", sync_key)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn remove_roi_report(
    executor: impl sqlx::PgExecutor<'_>,
    report_key: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/config/queries/remove_roi_report.sql", report_key)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn finish_roi_sync(
    executor: impl sqlx::PgExecutor<'_>,
    sync_key: &str,
    owner: &str,
    status: &serde_json::value::RawValue,
    report: Option<&str>,
    report_key: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/finish_roi_sync.sql",
        sync_key,
        owner,
        sqlx::types::Json(status) as _,
        report,
        report_key
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn heartbeat_roi_sync(
    executor: impl sqlx::PgExecutor<'_>,
    sync_key: &str,
    owner: &str,
    status: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/heartbeat_roi_sync.sql",
        sync_key,
        owner,
        sqlx::types::Json(status) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn roi_sync_status(
    executor: impl sqlx::PgExecutor<'_>,
    sync_key: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/roi_sync_status.sql", sync_key)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_instance_setting(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    candidate: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/config/queries/insert_instance_setting.sql",
        param_name,
        candidate
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn instance_setting(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/instance_setting.sql", param_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn save_telemetry_settings(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    payload: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/config/queries/save_telemetry_settings.sql",
        param_name,
        sqlx::types::Json(payload) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn telemetry_settings(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/telemetry_settings.sql", param_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn external_budget_reference(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/external_budget_reference.sql",
        budget_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_config_param(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/config/queries/lock_config_param.sql", param_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn delete_stale_params(
    executor: impl sqlx::PgExecutor<'_>,
    prefix: &str,
    before: chrono::DateTime<chrono::Utc>,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/config/queries/delete_stale_params.sql", prefix, before)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn initialize_revision(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    value: &serde_json::value::RawValue,
    revision: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/config/queries/initialize_revision.sql",
        param_name,
        sqlx::types::Json(value) as _,
        revision
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn change_revision(
    executor: impl sqlx::PgExecutor<'_>,
    param_name: &str,
    value: &serde_json::value::RawValue,
    revision: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/config/queries/change_revision.sql",
        param_name,
        sqlx::types::Json(value) as _,
        revision
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn first_matching_record(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config/queries/first_matching_record.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_optional(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::find_config_params;
    use crate::test_support::database_pool;

    async fn clear_config(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture cleanup is outside the compile-checked query set"
        )]
        let result = sqlx::query(r#"DELETE FROM "LiteLLM_Config""#)
            .execute(&mut **tx)
            .await;
        result.map(|_| ())
    }

    async fn insert_config(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_Config" (param_name, param_value, reload_revision)
            VALUES ('general_settings', '{"store_model_in_db": true}', 0),
                   ('litellm_settings', NULL, 0),
                   ('router_settings', '{"routing_strategy": "simple-shuffle"}', 7),
                   ('ui_settings', '{"disable_model_add_for_internal_users": true}', 0)
            "#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_requested_params_with_values_and_revisions(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_config(&mut tx).await?;
        insert_config(&mut tx).await?;

        let mut found = find_config_params(
            &mut *tx,
            &names(&[
                "general_settings",
                "litellm_settings",
                "router_settings",
                "not_stored",
            ]),
        )
        .await?;
        found.sort_by(|left, right| left.param_name.cmp(&right.param_name));

        assert_eq!(
            found
                .iter()
                .map(|row| (
                    row.param_name.as_str(),
                    row.param_value.as_ref().map(|value| value.get()),
                    row.reload_revision,
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    "general_settings",
                    Some(r#"{"store_model_in_db": true}"#),
                    0
                ),
                ("litellm_settings", None, 0),
                (
                    "router_settings",
                    Some(r#"{"routing_strategy": "simple-shuffle"}"#),
                    7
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
        clear_config(&mut tx).await?;

        assert_eq!(
            find_config_params(
                &mut *tx,
                &names(&["general_settings", "environment_variables"])
            )
            .await?,
            vec![]
        );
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
    async fn config_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_Config" ("param_name", "param_value")
                VALUES ($1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "param_name"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::record_by_param_name(&mut *tx, &key).await?,
            "param_name",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["param_value"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_param_name(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(super::records(&mut *tx).await?, "param_name", &id)?;
        projected_record(
            super::first_record_by_param_name(&mut *tx, &key).await?,
            "param_name",
            &id,
        )?;
        Ok(())
    }
}
