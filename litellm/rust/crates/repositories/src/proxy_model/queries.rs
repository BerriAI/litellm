//! Reads and writes `LiteLLM_ProxyModelTable`, the model deployments added through the proxy's API.

use chrono::NaiveDateTime;
use serde::Serialize;
use serde_json::value::RawValue;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use super::repository::NewProxyModel;
use crate::RawJson;

/// One `LiteLLM_ProxyModelTable` row. `litellm_params` and `model_info` are exactly as stored, so the
/// deployment's credentials in `litellm_params` are still encrypted.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct ProxyModel {
    pub model_id: String,
    pub model_name: String,
    pub litellm_params: RawJson,
    pub model_info: Option<RawJson>,
    pub blocked: bool,
    #[serde(serialize_with = "crate::utc_timestamp::serialize")]
    pub created_at: NaiveDateTime,
    pub created_by: String,
    #[serde(serialize_with = "crate::utc_timestamp::serialize")]
    pub updated_at: NaiveDateTime,
    pub updated_by: String,
}

/// Every row, in no particular order.
pub(super) async fn find_proxy_models(
    executor: impl PgExecutor<'_>,
) -> Result<Vec<ProxyModel>, Error> {
    Ok(
        sqlx::query_file_as!(ProxyModel, "src/proxy_model/queries/find_proxy_models.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn insert_proxy_model(
    executor: impl PgExecutor<'_>,
    model: &NewProxyModel,
) -> Result<ProxyModel, Error> {
    Ok(sqlx::query_file_as!(
        ProxyModel,
        "src/proxy_model/queries/insert_proxy_model.sql",
        model.model_id,
        model.model_name,
        Json(&model.litellm_params) as _,
        Json(&model.model_info) as _,
        model.blocked,
        model.written_by
    )
    .fetch_one(executor)
    .await?)
}

/// The row after the write, or `None` when no row has that id.
pub(super) async fn set_proxy_model_blocked(
    executor: impl PgExecutor<'_>,
    model_id: &str,
    blocked: bool,
    written_by: &str,
) -> Result<Option<ProxyModel>, Error> {
    Ok(sqlx::query_file_as!(
        ProxyModel,
        "src/proxy_model/queries/set_proxy_model_blocked.sql",
        model_id,
        blocked,
        written_by
    )
    .fetch_optional(executor)
    .await?)
}

/// Whether a row had that id. `updated_by` keeps naming the last writer of the deployment itself.
pub(super) async fn set_proxy_model_info(
    executor: impl PgExecutor<'_>,
    model_id: &str,
    model_info: &RawValue,
) -> Result<bool, Error> {
    let written = sqlx::query_file!(
        "src/proxy_model/queries/set_proxy_model_info.sql",
        model_id,
        Json(model_info) as _
    )
    .execute(executor)
    .await?;
    Ok(written.rows_affected() > 0)
}

pub(super) async fn record_by_model_id(
    executor: impl sqlx::PgExecutor<'_>,
    model_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/proxy_model/queries/record_by_model_id.sql", model_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_model_name_in(
    executor: impl sqlx::PgExecutor<'_>,
    model_name_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/records_by_model_name_in.sql",
        model_name_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_model_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    model_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/records_by_model_id_in.sql",
        model_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/proxy_model/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_model_id_not(
    executor: impl sqlx::PgExecutor<'_>,
    model_id_not: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/records_by_model_id_not.sql",
        model_id_not
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_model_name(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/records_by_model_name.sql",
        model_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_by_model_id(
    executor: impl sqlx::PgExecutor<'_>,
    model_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/proxy_model/queries/delete_by_model_id.sql", model_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn backing_deployments(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/backing_deployments.sql",
        model_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn extend_model_allowlists(
    executor: impl sqlx::PgExecutor<'_>,
    previous: &str,
    replacement: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/extend_model_allowlists.sql",
        previous,
        replacement
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn replace_model_allowlists(
    executor: impl sqlx::PgExecutor<'_>,
    previous: &str,
    replacement: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/replace_model_allowlists.sql",
        previous,
        replacement
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn change_parameters(
    executor: impl sqlx::PgExecutor<'_>,
    model_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/change_parameters.sql",
        model_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn lock_tag_models(
    executor: impl sqlx::PgExecutor<'_>,
    model_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/proxy_model/queries/lock_tag_models.sql", model_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn try_lock_access_group(
    executor: impl sqlx::PgExecutor<'_>,
    access_group: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/try_lock_access_group.sql",
        access_group
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn try_lock_access_group_models(
    executor: impl sqlx::PgExecutor<'_>,
    model_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/try_lock_access_group_models.sql",
        model_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn apply_access_group_changes(
    executor: impl sqlx::PgExecutor<'_>,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/proxy_model/queries/apply_access_group_changes.sql",
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn insert_deployment(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/insert_deployment.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_deployment(
    executor: impl sqlx::PgExecutor<'_>,
    model_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/change_deployment.sql",
        model_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn lock_capability(
    executor: impl sqlx::PgExecutor<'_>,
    key: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/proxy_model/queries/lock_capability.sql", key)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_model(
    executor: impl sqlx::PgExecutor<'_>,
    model_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/proxy_model/queries/lock_model.sql", model_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn routers_claiming_capability(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::RoutersClaimingCapabilityParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::RoutersClaimingCapabilityParams {
        except_id,
        capability,
        built_in_tiers,
        llm_types,
        operator_fields,
        default_instructions,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/routers_claiming_capability.sql",
        except_id,
        capability,
        built_in_tiers,
        llm_types,
        operator_fields,
        default_instructions
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn team_deployments(
    executor: impl sqlx::PgExecutor<'_>,
    prefix: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/proxy_model/queries/team_deployments.sql", prefix)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn strategy_router_identities(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: Option<&str>,
    model_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/strategy_router_identities.sql",
        model_name,
        model_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_team_deployments(
    executor: impl sqlx::PgExecutor<'_>,
    model_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/proxy_model/queries/delete_team_deployments.sql",
        model_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn count_searched_models(
    executor: impl sqlx::PgExecutor<'_>,
    search: &str,
    model_name: Option<&str>,
    blocked: Option<bool>,
    router_ids: &[String],
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/count_searched_models.sql",
        search,
        model_name,
        blocked,
        router_ids
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn searched_models(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::SearchedModelsParams<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    let super::SearchedModelsParams {
        search,
        model_name,
        blocked,
        router_ids,
        take,
    } = input;
    Ok(sqlx::query_file_scalar!(
        "src/proxy_model/queries/searched_models.sql",
        search,
        model_name,
        blocked,
        router_ids,
        take
    )
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use chrono::NaiveDate;
    use rstest::rstest;
    use serde_json::{json, value::RawValue};
    use sqlx::{Acquire, PgPool, Postgres, Transaction};

    use super::{
        ProxyModel, find_proxy_models, insert_proxy_model, set_proxy_model_blocked,
        set_proxy_model_info,
    };
    use crate::proxy_model::repository::NewProxyModel;
    use crate::test_support::{database_pool, leave_utc};

    async fn clear_models(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture cleanup is outside the compile-checked query set"
        )]
        let result = sqlx::query(r#"DELETE FROM "LiteLLM_ProxyModelTable""#)
            .execute(&mut **tx)
            .await;
        result.map(|_| ())
    }

    async fn insert_models(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_ProxyModelTable" (
                model_id, model_name, litellm_params, model_info, blocked,
                created_at, created_by, updated_at, updated_by
            )
            VALUES ('model-a', 'gpt', '{"model": "openai/gpt-5", "api_key": "encrypted-a"}',
                    '{"team_id": "team-1"}', false,
                    '2026-11-01 00:00:00', 'admin', '2026-11-02 12:30:00.250', 'editor'),
                   ('model-b', 'claude', '{"model": "anthropic/claude", "litellm_credential_name": "shared"}',
                    NULL, true,
                    '2026-11-03 00:00:00', 'admin', '2026-11-03 00:00:00', 'admin')
            "#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_every_model_row(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        clear_models(&mut tx).await?;
        insert_models(&mut tx).await?;

        let mut found = find_proxy_models(&mut *tx).await?;
        found.sort_by(|left, right| left.model_id.cmp(&right.model_id));

        assert_eq!(
            found
                .iter()
                .map(|model| (
                    model.model_id.as_str(),
                    model.model_name.as_str(),
                    model.litellm_params.get(),
                    model.model_info.as_ref().map(|info| info.get()),
                    model.blocked,
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    "model-a",
                    "gpt",
                    r#"{"model": "openai/gpt-5", "api_key": "encrypted-a"}"#,
                    Some(r#"{"team_id": "team-1"}"#),
                    false,
                ),
                (
                    "model-b",
                    "claude",
                    r#"{"model": "anthropic/claude", "litellm_credential_name": "shared"}"#,
                    None,
                    true,
                ),
            ]
        );
        let audit = found.first().map(|model| {
            (
                model.created_at,
                model.created_by.as_str(),
                model.updated_at,
                model.updated_by.as_str(),
            )
        });
        assert_eq!(
            audit,
            Some((
                NaiveDate::from_ymd_opt(2026, 11, 1)
                    .and_then(|day| day.and_hms_opt(0, 0, 0))
                    .ok_or("valid timestamp")?,
                "admin",
                NaiveDate::from_ymd_opt(2026, 11, 2)
                    .and_then(|day| day.and_hms_milli_opt(12, 30, 0, 250))
                    .ok_or("valid timestamp")?,
                "editor",
            ))
        );
        assert_eq!(
            found.last().map(serde_json::to_value).transpose()?,
            Some(json!({
                "model_id": "model-b",
                "model_name": "claude",
                "litellm_params": {"model": "anthropic/claude", "litellm_credential_name": "shared"},
                "model_info": null,
                "blocked": true,
                "created_at": "2026-11-03T00:00:00+00:00",
                "created_by": "admin",
                "updated_at": "2026-11-03T00:00:00+00:00",
                "updated_by": "admin",
            }))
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
        clear_models(&mut tx).await?;

        assert_eq!(find_proxy_models(&mut *tx).await?, vec![]);
        Ok(())
    }

    fn new_model(model_name: &str) -> Result<NewProxyModel, serde_json::Error> {
        Ok(NewProxyModel {
            model_id: "model-new".to_owned(),
            model_name: model_name.to_owned(),
            litellm_params: RawValue::from_string(r#"{"model": "ciphertext"}"#.to_owned())?,
            model_info: RawValue::from_string(r#"{"id": "model-new"}"#.to_owned())?,
            blocked: false,
            written_by: "admin".to_owned(),
        })
    }

    fn stored(model: &ProxyModel) -> (&str, &str, Option<&str>, bool, &str, &str) {
        (
            model.model_name.as_str(),
            model.litellm_params.get(),
            model.model_info.as_ref().map(|info| info.get()),
            model.blocked,
            model.created_by.as_str(),
            model.updated_by.as_str(),
        )
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn insert_answers_the_stored_row_and_leaves_a_taken_id_alone(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        clear_models(&mut tx).await?;

        let created = insert_proxy_model(&mut *tx, &new_model("模型")?).await?;
        let mut conflict = tx.begin().await?;
        let error = insert_proxy_model(&mut *conflict, &new_model("other")?)
            .await
            .expect_err("duplicate insert");
        assert_eq!(
            error.failure(),
            Some(litellm_db::DbFailure::UniqueViolation)
        );
        conflict.rollback().await?;
        assert_eq!(
            stored(&created),
            (
                "模型",
                r#"{"model": "ciphertext"}"#,
                Some(r#"{"id": "model-new"}"#),
                false,
                "admin",
                "admin"
            )
        );
        assert_eq!(created.created_at, created.updated_at);
        assert!((chrono::Utc::now().naive_utc() - created.created_at).num_minutes() < 5);
        assert_eq!(find_proxy_models(&mut *tx).await?, vec![created]);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn updates_change_only_their_columns_and_say_when_no_row_has_the_id(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        clear_models(&mut tx).await?;
        insert_models(&mut tx).await?;
        let info = RawValue::from_string(r#"{"access_groups": ["prod"]}"#.to_owned())?;

        let blocked = set_proxy_model_blocked(&mut *tx, "model-a", true, "blocker")
            .await?
            .ok_or("model-a is stored")?;
        let informed = set_proxy_model_info(&mut *tx, "model-a", &info).await?;
        let missing = (
            set_proxy_model_blocked(&mut *tx, "absent", true, "blocker").await?,
            set_proxy_model_info(&mut *tx, "absent", &info).await?,
        );
        let found = find_proxy_models(&mut *tx).await?;
        let after = found
            .iter()
            .find(|model| model.model_id == "model-a")
            .ok_or("model-a is stored")?;

        let params = r#"{"model": "openai/gpt-5", "api_key": "encrypted-a"}"#;
        assert_eq!(
            stored(&blocked),
            (
                "gpt",
                params,
                Some(r#"{"team_id": "team-1"}"#),
                true,
                "admin",
                "blocker"
            )
        );
        assert!(informed);
        assert_eq!(missing, (None, false));
        assert_eq!(
            stored(after),
            (
                "gpt",
                params,
                Some(r#"{"access_groups": ["prod"]}"#),
                true,
                "admin",
                "blocker"
            )
        );
        assert!((chrono::Utc::now().naive_utc() - after.updated_at).num_minutes() < 5);
        assert!(after.created_at < after.updated_at);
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
    async fn proxy_model_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_ProxyModelTable" (
                        "model_id", "model_name", "litellm_params", "created_by",
                        "updated_by"
                    )
                VALUES (
                        $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, $1::text,
                        $1::text
                    )
                RETURNING "model_id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::record_by_model_id(&mut *tx, &key).await?,
            "model_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["litellm_params"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_model_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_model_name_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "model_id",
            &id,
        )?;
        assert!(
            super::records_by_model_name_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_model_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "model_id",
            &id,
        )?;
        assert!(
            super::records_by_model_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(super::records(&mut *tx).await?, "model_id", &id)?;
        projected_record(
            super::records_by_model_id_not(&mut *tx, "missing").await?,
            "model_id",
            &id,
        )?;
        projected_record(
            super::records_by_model_name(&mut *tx, &key).await?,
            "model_id",
            &id,
        )?;
        assert!(
            super::records_by_model_name(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        Ok(())
    }
}
