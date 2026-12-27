//! `LiteLLM_EndUserTable` reads: one end user with the budget and object permission it links, and the ids of
//! end users that restrict something auth enforces

use serde::Serialize;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use crate::{ObjectPermission, budget::Budget};

/// One `LiteLLM_EndUserTable` row with the budget and object permission it links, as the end user repository hands it out
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct EndUserRecord {
    pub user_id: String,
    pub alias: Option<String>,
    pub spend: f64,
    pub allowed_model_region: Option<String>,
    pub default_model: Option<String>,
    pub models: Vec<String>,
    pub budget_id: Option<String>,
    pub litellm_budget_table: Option<Json<Budget>>,
    pub object_permission_id: Option<String>,
    pub object_permission: Option<Json<ObjectPermission>>,
    pub blocked: bool,
}

impl EndUserRecord {
    /// The `spend` column, what a budget counter for this row is seeded and floored from.
    pub fn spend(&self) -> f64 {
        self.spend
    }
}

/// The end user `end_user_id` with its linked budget and object permission, or `None` when no row exists
pub(super) async fn find_end_user_record(
    executor: impl PgExecutor<'_>,
    end_user_id: &str,
) -> Result<Option<EndUserRecord>, Error> {
    Ok(sqlx::query_file_as!(
        EndUserRecord,
        "src/end_user/queries/find_end_user_record.sql",
        end_user_id
    )
    .fetch_optional(executor)
    .await?)
}

/// Ids of end users whose row restricts something auth enforces, at most `limit` of them
pub(super) async fn find_restricted_end_user_ids(
    executor: impl PgExecutor<'_>,
    limit: i64,
) -> Result<Vec<String>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/find_restricted_end_user_ids.sql",
        limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/end_user/queries/record_by_user_id.sql", user_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/end_user/queries/records_by_user_id_in.sql", user_id_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn first_record_by_user_id_with_budget_and_object_permission(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/first_record_by_user_id_with_budget_and_object_permission.sql",
        user_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/end_user/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn first_record_by_user_id_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/first_record_by_user_id_with_budget.sql",
        user_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_budget_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/records_by_budget_id_in.sql",
        budget_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn upsert_user_id_and_blocked(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    blocked: bool,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/upsert_user_id_and_blocked.sql",
        user_id,
        blocked
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn delete_rows_by_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id_in: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/end_user/queries/delete_rows_by_user_id_in.sql",
        user_id_in
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn charge_user(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/end_user/queries/charge_user.sql", user_id, cost)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn reset_window_spend(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/end_user/queries/reset_window_spend.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn end_user_reset_page(
    executor: impl sqlx::PgExecutor<'_>,
    cursor: &str,
    budget_ids: &[String],
    include_unlinked: bool,
    only_spent: bool,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/end_user_reset_page.sql",
        cursor,
        budget_ids,
        include_unlinked,
        only_spent,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn budget_metrics_page(
    executor: impl sqlx::PgExecutor<'_>,
    include_default: bool,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/budget_metrics_page.sql",
        include_default,
        skip,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn budget_metrics_count(
    executor: impl sqlx::PgExecutor<'_>,
    include_default: bool,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/budget_metrics_count.sql",
        include_default
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn upsert_end_user(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/upsert_end_user.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn end_user_page(
    executor: impl sqlx::PgExecutor<'_>,
    search: Option<&str>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/end_user/queries/end_user_page.sql", search, take, skip)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn create_end_user(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/create_end_user.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_end_user(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/end_user/queries/change_end_user.sql",
        user_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn unblock_users(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/end_user/queries/unblock_users.sql", user_ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use crate::test_support::{database_pool, insert_budget};
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    async fn insert_end_user(
        tx: &mut Transaction<'_, Postgres>,
        user_id: &str,
        spend: f64,
        blocked: bool,
        budget_id: Option<&str>,
    ) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_EndUserTable" (user_id, spend, blocked, budget_id)
            VALUES ($1, $2, $3, $4)
            "#,
        )
        .bind(user_id)
        .bind(spend)
        .bind(blocked)
        .bind(budget_id)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn end_user_record_carries_budget_and_object_permission(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_budget(&mut tx, "end-user-record-budget").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let _ = sqlx::query(
            r#"
            WITH permission AS (
                INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, models, mcp_tool_permissions)
                VALUES ('end-user-record-permission', ARRAY['gpt-4o'], '{"server": ["tool"]}')
            )
            INSERT INTO "LiteLLM_EndUserTable"
                (user_id, alias, spend, allowed_model_region, models, budget_id, object_permission_id, blocked)
            VALUES ('end-user-record', 'alias', 2.5, 'eu', ARRAY['gpt-4o'], 'end-user-record-budget',
                    'end-user-record-permission', true)
            "#,
        )
        .execute(&mut *tx)
        .await?;

        let record = super::find_end_user_record(&mut *tx, "end-user-record")
            .await?
            .ok_or("end user row missing")?;

        let encoded = serde_json::to_value(&record)?;
        assert_eq!(
            encoded["litellm_budget_table"]["budget_id"],
            "end-user-record-budget"
        );
        assert_eq!(
            encoded["litellm_budget_table"]["created_at"],
            "2026-11-01T00:00:00+00:00"
        );
        assert_eq!(
            serde_json::to_value(&record.object_permission)?,
            serde_json::json!({
                "object_permission_id": "end-user-record-permission",
                "mcp_servers": [],
                "mcp_access_groups": [],
                "mcp_tool_permissions": {"server": ["tool"]},
                "vector_stores": [],
                "agents": [],
                "agent_access_groups": [],
                "models": ["gpt-4o"],
                "blocked_tools": [],
                "mcp_toolsets": [],
                "search_tools": [],
                "mcp_tool_search_enabled": null,
                "mcp_tool_search_ranking": null,
                "mcp_tool_search_embedding_model": null,
                "skills": [],
                "mcp_auth_profiles": null,
            })
        );
        assert_eq!(
            (
                encoded["user_id"].clone(),
                encoded["alias"].clone(),
                encoded["spend"].clone(),
                encoded["allowed_model_region"].clone(),
                encoded["models"].clone(),
                encoded["blocked"].clone(),
            ),
            (
                serde_json::json!("end-user-record"),
                serde_json::json!("alias"),
                serde_json::json!(2.5),
                serde_json::json!("eu"),
                serde_json::json!(["gpt-4o"]),
                serde_json::json!(true),
            )
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn end_user_record_without_links(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_end_user(&mut tx, "end-user-record-plain", 0.0, false, None).await?;

        let record = super::find_end_user_record(&mut *tx, "end-user-record-plain")
            .await?
            .ok_or("end user row missing")?;

        assert!(record.litellm_budget_table.is_none() && record.object_permission.is_none());
        assert!(
            super::find_end_user_record(&mut *tx, "end-user-record-missing")
                .await?
                .is_none()
        );
        Ok(())
    }

    #[rstest]
    #[case::unrestricted("restricted-ids-plain", None, false)]
    #[case::blocked(
        "restricted-ids-blocked",
        Some(r#"UPDATE "LiteLLM_EndUserTable" SET blocked = true WHERE user_id = $1"#),
        true
    )]
    #[case::region(
        "restricted-ids-region",
        Some(
            r#"UPDATE "LiteLLM_EndUserTable" SET allowed_model_region = 'eu' WHERE user_id = $1"#
        ),
        true
    )]
    #[case::default_model(
        "restricted-ids-default-model",
        Some(r#"UPDATE "LiteLLM_EndUserTable" SET default_model = 'gpt-4o' WHERE user_id = $1"#),
        true
    )]
    #[case::models(
        "restricted-ids-models",
        Some(r#"UPDATE "LiteLLM_EndUserTable" SET models = ARRAY['gpt-4o'] WHERE user_id = $1"#),
        true
    )]
    #[case::empty_models(
        "restricted-ids-empty-models",
        Some(r#"UPDATE "LiteLLM_EndUserTable" SET models = ARRAY[]::text[] WHERE user_id = $1"#),
        false
    )]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn restricted_end_user_ids_match_the_registry_predicate(
        #[case] user_id: &str,
        #[case] restriction: Option<&'static str>,
        #[case] restricted: bool,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_end_user(&mut tx, user_id, 0.0, false, None).await?;
        if let Some(restriction) = restriction {
            #[expect(
                clippy::disallowed_methods,
                reason = "Fixture updates are outside the compile-checked query set"
            )]
            let _ = sqlx::query(restriction)
                .bind(user_id)
                .execute(&mut *tx)
                .await?;
        }

        let ids = super::find_restricted_end_user_ids(&mut *tx, i64::MAX).await?;

        assert_eq!(ids.contains(&user_id.to_owned()), restricted);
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
    async fn end_user_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                WITH budget_row AS (
                    INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "budget_id"
                ),
                object_permission_row AS (
                    INSERT INTO "LiteLLM_ObjectPermissionTable" ("object_permission_id")
                    VALUES ($1::text)
                    RETURNING "object_permission_id"
                ),
                end_user_row AS (
                    INSERT INTO "LiteLLM_EndUserTable" ("user_id", "budget_id", "object_permission_id")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "user_id"
                )
                SELECT "user_id"::text FROM end_user_row
            "#, &key).await?;
        projected_record(
            super::record_by_user_id(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::record_by_user_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_user_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::records_by_user_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        let row = projected_record(
            super::first_record_by_user_id_with_budget_and_object_permission(&mut *tx, &key)
                .await?,
            "user_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        projected_record(super::records(&mut *tx).await?, "user_id", &id)?;
        let row = projected_record(
            super::first_record_by_user_id_with_budget(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        projected_record(
            super::records_by_budget_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::records_by_budget_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        Ok(())
    }
}
