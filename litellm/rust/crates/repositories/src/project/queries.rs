//! Reads one `LiteLLM_ProjectTable` row with its budget, as project auth checks see it.

use chrono::NaiveDateTime;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use crate::{RawJson, budget::Budget, utc_timestamp};

/// One `LiteLLM_ProjectTable` row and the `LiteLLM_BudgetTable` row its `budget_id` names, if it exists.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct Project {
    pub project_id: String,
    pub project_alias: Option<String>,
    pub description: Option<String>,
    pub team_id: Option<String>,
    pub budget_id: Option<String>,
    pub metadata: RawJson,
    pub models: Vec<String>,
    pub spend: f64,
    pub model_spend: RawJson,
    pub model_rpm_limit: RawJson,
    pub model_tpm_limit: RawJson,
    pub blocked: bool,
    pub object_permission_id: Option<String>,
    #[serde(with = "utc_timestamp")]
    pub created_at: NaiveDateTime,
    pub created_by: String,
    #[serde(with = "utc_timestamp")]
    pub updated_at: NaiveDateTime,
    pub updated_by: String,
    pub litellm_budget_table: Option<Json<Budget>>,
}

impl Project {
    /// The `spend` column, what a budget counter for this row is seeded and floored from.
    pub fn spend(&self) -> f64 {
        self.spend
    }
}

pub(super) async fn find_project(
    executor: impl PgExecutor<'_>,
    project_id: &str,
) -> Result<Option<Project>, Error> {
    Ok(
        sqlx::query_file_as!(Project, "src/project/queries/find_project.sql", project_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_by_project_id(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/project/queries/record_by_project_id.sql", project_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_with_budget_and_object_permission(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/records_with_budget_and_object_permission.sql"
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_project_id_with_budget_and_object_permission(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/record_by_project_id_with_budget_and_object_permission.sql",
        project_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_team_id(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/project/queries/records_by_team_id.sql", team_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn delete_by_project_id(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/project/queries/delete_by_project_id.sql", project_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn app_resource_page(
    executor: impl sqlx::PgExecutor<'_>,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/project/queries/app_resource_page.sql", skip, take)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn project_model_spend(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/project/queries/project_model_spend.sql", project_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_project_allowlists(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/lock_project_allowlists.sql",
        model_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/project/queries/increment_spend.sql", project_id, cost)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn lock_budget(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/project/queries/lock_budget.sql", project_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn assign_budget(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/assign_budget.sql",
        project_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn visible_projects(
    executor: impl sqlx::PgExecutor<'_>,
    team_ids: &[String],
    organization_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/visible_projects.sql",
        team_ids,
        organization_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn insert_project(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/insert_project.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_project(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/change_project.sql",
        project_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn rows_for_spend_reset(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/project/queries/rows_for_spend_reset.sql", budget_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn reset_linked_spend(
    executor: impl sqlx::PgExecutor<'_>,
    budgets: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/project/queries/reset_linked_spend.sql",
        sqlx::types::Json(budgets) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_reset_rows(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/project/queries/lock_reset_rows.sql", budget_ids)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn other_project_allocations(
    executor: impl sqlx::PgExecutor<'_>,
    field: &str,
    owner_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/other_project_allocations.sql",
        field,
        owner_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn first_record_by_project_alias(
    executor: impl sqlx::PgExecutor<'_>,
    project_alias: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/first_record_by_project_alias.sql",
        project_alias
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_project(
    executor: impl sqlx::PgExecutor<'_>,
    project_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/project/queries/update_project.sql",
        project_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::find_project;
    use crate::test_support::{database_pool, insert_budget};

    async fn insert_project(
        tx: &mut Transaction<'_, Postgres>,
        project_id: &str,
        budget_id: Option<&str>,
    ) -> Result<(), sqlx::Error> {
        if let Some(budget_id) = budget_id {
            insert_budget(tx, budget_id).await?;
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_ProjectTable"
                (project_id, project_alias, team_id, budget_id, metadata, models, spend, model_spend, blocked,
                 created_at, created_by, updated_at, updated_by)
            VALUES ($1, 'alias', NULL, $2, '{"k": "v"}', '{m1,m2}', 3.25, '{"m1": 1.0}', true,
                    '2026-01-02 03:04:05.678', 'creator', '2026-02-03 04:05:06.789', 'updater')
            "#,
        )
        .bind(project_id)
        .bind(budget_id)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[case::with_budget(Some("project-budget"))]
    #[case::without_budget(None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_project_with_its_budget(
        #[case] budget_id: Option<&str>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_project(&mut tx, "project-1", budget_id).await?;

        let found = find_project(&mut *tx, "project-1")
            .await?
            .ok_or("row missing")?;

        let budget = budget_id.map(|budget_id| {
            serde_json::json!({
                "budget_id": budget_id,
                "name": "team default",
                "max_budget": 10.5,
                "soft_budget": 8.0,
                "max_parallel_requests": 3,
                "tpm_limit": 1000,
                "rpm_limit": 10,
                "tpd_limit": 50000,
                "model_max_budget": {"gpt-4o": {"max_budget": 1.0}},
                "model_tpm_limit": {"gpt-4o": 100},
                "model_rpm_limit": {"gpt-4o": 5},
                "budget_duration": "30d",
                "budget_limits": null,
                "cap_policy": null,
                "budget_reset_at": "2026-12-01T00:00:00+00:00",
                "budget_reset_count": 2,
                "allowed_models": ["gpt-4o"],
                "temp_budget_increase": 1.5,
                "temp_budget_expiry": "2026-11-20T12:30:00.250+00:00",
                "created_at": "2026-11-01T00:00:00+00:00",
                "created_by": "db-query-test",
                "updated_at": "2026-11-02T00:00:00+00:00",
                "updated_by": "db-query-test",
            })
        });
        assert_eq!(
            serde_json::to_value(&found)?,
            serde_json::json!({
                "project_id": "project-1",
                "project_alias": "alias",
                "description": null,
                "team_id": null,
                "budget_id": budget_id,
                "metadata": {"k": "v"},
                "models": ["m1", "m2"],
                "spend": 3.25,
                "model_spend": {"m1": 1.0},
                "model_rpm_limit": {},
                "model_tpm_limit": {},
                "blocked": true,
                "object_permission_id": null,
                "created_at": "2026-01-02T03:04:05.678+00:00",
                "created_by": "creator",
                "updated_at": "2026-02-03T04:05:06.789+00:00",
                "updated_by": "updater",
                "litellm_budget_table": budget,
            })
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn missing_row_is_none(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        assert!(find_project(&pool, "project-missing").await?.is_none());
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
    async fn project_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                WITH team_row AS (
                    INSERT INTO "LiteLLM_TeamTable" ("team_id")
                    VALUES ($1::text)
                    RETURNING "team_id"
                ),
                budget_row AS (
                    INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "budget_id"
                ),
                object_permission_row AS (
                    INSERT INTO "LiteLLM_ObjectPermissionTable" ("object_permission_id")
                    VALUES ($1::text)
                    RETURNING "object_permission_id"
                ),
                project_row AS (
                    INSERT INTO "LiteLLM_ProjectTable" (
                            "project_id", "team_id", "budget_id", "metadata",
                            "object_permission_id", "created_by", "updated_by"
                        )
                    VALUES (
                            $1::text, $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb,
                            $1::text, $1::text, $1::text
                        )
                    RETURNING "project_id"
                )
                SELECT "project_id"::text FROM project_row
            "#, &key).await?;
        let row = projected_record(
            super::record_by_project_id(&mut *tx, &key).await?,
            "project_id",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["metadata"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_project_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        let row = projected_record(
            super::records_with_budget_and_object_permission(&mut *tx).await?,
            "project_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        let row = projected_record(
            super::record_by_project_id_with_budget_and_object_permission(&mut *tx, &key).await?,
            "project_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        assert!(
            super::record_by_project_id_with_budget_and_object_permission(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_team_id(&mut *tx, &key).await?,
            "project_id",
            &id,
        )?;
        assert!(
            super::records_by_team_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        Ok(())
    }
}
