//! `LiteLLM_OrganizationTable` reads for auth: one by id, with its `LiteLLM_BudgetTable` row nested in on request, or
//! the rows sharing an alias.

use serde::Serialize;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use crate::{RawJson, budget::Budget};

/// One `LiteLLM_OrganizationTable` row, with its budget only when the caller asked for it, as the host's
/// `LiteLLM_OrganizationTable` model reads it
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct Organization {
    pub organization_id: String,
    pub organization_alias: String,
    pub budget_id: String,
    pub metadata: RawJson,
    pub models: Vec<String>,
    pub spend: f64,
    pub model_spend: RawJson,
    pub object_permission_id: Option<String>,
    pub created_by: String,
    pub updated_by: String,
    pub litellm_budget_table: Option<Json<Budget>>,
}

impl Organization {
    /// The `spend` column, what a budget counter for this row is seeded and floored from.
    pub fn spend(&self) -> f64 {
        self.spend
    }
}

/// The organization `organization_id`, joined to its budget when `include_budget_table` is set, or `None` when no row has
/// that id.
pub(super) async fn find_organization(
    executor: impl PgExecutor<'_>,
    organization_id: &str,
    include_budget_table: bool,
) -> Result<Option<Organization>, Error> {
    Ok(sqlx::query_file_as!(
        Organization,
        "src/organization/queries/find_organization.sql",
        organization_id,
        include_budget_table,
    )
    .fetch_optional(executor)
    .await?)
}

/// Up to two organizations whose alias is `organization_alias`, without their budgets, so a caller can tell a
/// unique alias from a shared one.
pub(super) async fn find_organizations_by_alias(
    executor: impl PgExecutor<'_>,
    organization_alias: &str,
) -> Result<Vec<Organization>, Error> {
    Ok(sqlx::query_file_as!(
        Organization,
        "src/organization/queries/find_organizations_by_alias.sql",
        organization_alias,
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_organization_id_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/record_by_organization_id_with_budget.sql",
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_with_budget_by_created_at_desc_take_skip(
    executor: impl sqlx::PgExecutor<'_>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/records_with_budget_by_created_at_desc_take_skip.sql",
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn count_records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/organization/queries/count_records.sql")
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn record_by_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/record_by_organization_id.sql",
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_organization_id_with_budget_and_members_and_teams(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/record_by_organization_id_with_budget_and_members_and_teams.sql",
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_organization_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/records_by_organization_id_in.sql",
        organization_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_by_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/delete_by_organization_id.sql",
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_organization_id_in_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/records_by_organization_id_in_with_budget.sql",
        organization_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/organization/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn organizations_with_members_and_teams(
    executor: impl sqlx::PgExecutor<'_>,
    organization_ids: Option<&[String]>,
    alias: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/organizations_with_members_and_teams.sql",
        organization_ids,
        alias
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_org_allowlists(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/lock_org_allowlists.sql",
        model_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization/queries/increment_spend.sql",
        organization_id,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn organization_detail(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/organization_detail.sql",
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_organization(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/insert_organization.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_organization(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/change_organization.sql",
        organization_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn rows_for_spend_reset(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/rows_for_spend_reset.sql",
        budget_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn reset_linked_spend(
    executor: impl sqlx::PgExecutor<'_>,
    budgets: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization/queries/reset_linked_spend.sql",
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
    sqlx::query_file!("src/organization/queries/lock_reset_rows.sql", budget_ids)
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn count_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/organization/queries/count_by_id.sql", organization_id)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn first_record_by_organization_alias(
    executor: impl sqlx::PgExecutor<'_>,
    organization_alias: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/first_record_by_organization_alias.sql",
        organization_alias
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn create_organization(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/create_organization.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn update_organization(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/update_organization.sql",
        organization_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_organization(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization/queries/delete_organization.sql",
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use super::{find_organization, find_organizations_by_alias};
    use crate::test_support::{database_pool, insert_budget};
    use rstest::rstest;
    use sqlx::PgPool;

    #[rstest]
    #[case::with_budget(true, Some(Some(10.5)))]
    #[case::without_budget(false, None)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_organization_and_budget_on_request(
        #[case] include_budget_table: bool,
        #[case] expected_max_budget: Option<Option<f64>>,
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_budget(&mut tx, "org-budget").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture writes are outside the compile-checked query set"
        )]
        let _inserted = sqlx::query(
            r#"INSERT INTO "LiteLLM_OrganizationTable"
                   (organization_id, organization_alias, budget_id, models, metadata, created_by, updated_by)
               VALUES ('find-org', 'Org', 'org-budget', NULL, '{"k": [1]}', 'a', 'b')"#,
        )
        .execute(&mut *tx)
        .await?;

        let organization = find_organization(&mut *tx, "find-org", include_budget_table)
            .await?
            .ok_or("organization missing")?;

        assert_eq!(organization.organization_alias, "Org");
        assert!(organization.models.is_empty());
        assert_eq!(organization.metadata.get(), r#"{"k": [1]}"#);
        assert_eq!(
            organization
                .litellm_budget_table
                .map(|budget| budget.max_budget),
            expected_max_budget
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn missing_organization_is_none(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        assert!(
            find_organization(&pool, "no-such-org", true)
                .await?
                .is_none()
        );
        Ok(())
    }

    #[rstest]
    #[case::unique("Unique", &["org-alias-a"])]
    #[case::shared("Shared", &["org-alias-b", "org-alias-c"])]
    #[case::missing("No such org", &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_organizations_by_alias_without_budgets(
        #[case] alias: &str,
        #[case] expected: &[&str],
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_budget(&mut tx, "org-alias-budget").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture writes are outside the compile-checked query set"
        )]
        let _inserted = sqlx::query(
            r#"INSERT INTO "LiteLLM_OrganizationTable"
                   (organization_id, organization_alias, budget_id, created_by, updated_by)
               VALUES ('org-alias-a', 'Unique', 'org-alias-budget', 'a', 'b'),
                      ('org-alias-b', 'Shared', 'org-alias-budget', 'a', 'b'),
                      ('org-alias-c', 'Shared', 'org-alias-budget', 'a', 'b'),
                      ('org-alias-d', 'Shared', 'org-alias-budget', 'a', 'b')"#,
        )
        .execute(&mut *tx)
        .await?;

        let organizations = find_organizations_by_alias(&mut *tx, alias).await?;

        assert_eq!(
            organizations
                .iter()
                .map(|organization| (
                    organization.organization_id.as_str(),
                    organization.litellm_budget_table.is_some()
                ))
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|organization_id| (*organization_id, false))
                .collect::<Vec<_>>()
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
    async fn organization_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let before = super::count_records(&mut *tx).await?;
        let id = seed_record(&mut tx, r#"
                WITH budget_row AS (
                    INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "budget_id"
                ),
                organization_row AS (
                    INSERT INTO "LiteLLM_OrganizationTable" (
                            "organization_id", "organization_alias", "budget_id", "metadata",
                            "created_by", "updated_by"
                        )
                    VALUES (
                            $1::text, $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb,
                            $1::text, $1::text
                        )
                    RETURNING "organization_id"
                ),
                user_row AS (
                    INSERT INTO "LiteLLM_UserTable" ("user_id")
                    VALUES ($1::text)
                    RETURNING "user_id"
                ),
                organization_membership_row AS (
                    INSERT INTO "LiteLLM_OrganizationMembership" ("user_id", "organization_id")
                    VALUES ($1::text, $1::text)
                    RETURNING "user_id"
                ),
                team_row AS (
                    INSERT INTO "LiteLLM_TeamTable" ("team_id", "organization_id")
                    VALUES ($1::text, $1::text)
                    RETURNING "team_id"
                )
                SELECT "organization_id"::text FROM organization_row
            "#, &key).await?;
        let row = projected_record(
            super::record_by_organization_id_with_budget(&mut *tx, &key).await?,
            "organization_id",
            &id,
        )?;
        let data: serde_json::Value =
            serde_json::from_str(row["metadata"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert!(
            super::record_by_organization_id_with_budget(&mut *tx, "missing")
                .await?
                .is_none()
        );
        let row = projected_record(
            super::records_with_budget_by_created_at_desc_take_skip(&mut *tx, 100000, 0).await?,
            "organization_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert_eq!(super::count_records(&mut *tx).await?, before + 1);
        projected_record(
            super::record_by_organization_id(&mut *tx, &key).await?,
            "organization_id",
            &id,
        )?;
        assert!(
            super::record_by_organization_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        let row = projected_record(
            super::record_by_organization_id_with_budget_and_members_and_teams(&mut *tx, &key)
                .await?,
            "organization_id",
            &id,
        )?;
        assert_eq!(row["litellm_budget_table"]["budget_id"], key);
        assert_eq!(row["members"][0]["user_id"], key);
        assert_eq!(row["teams"][0]["team_id"], key);
        assert!(
            super::record_by_organization_id_with_budget_and_members_and_teams(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_organization_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "organization_id",
            &id,
        )?;
        assert!(
            super::records_by_organization_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        Ok(())
    }
}
