use serde::{Deserialize, Serialize};
use sqlx::{
    PgExecutor,
    types::{Json, chrono::NaiveDateTime},
};

use crate::Budget;

#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Deserialize, Serialize)]
pub struct CustomerOrgRow {
    pub customer_org_id: String,
    pub alias: Option<String>,
    pub spend: f64,
    pub budget: Option<Budget>,
}

#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Deserialize, Serialize)]
pub struct CustomerTeamRow {
    pub customer_team_id: String,
    pub alias: Option<String>,
    pub spend: f64,
    pub budget: Option<Budget>,
    pub budget_override: Option<Budget>,
    #[serde(serialize_with = "crate::utc_timestamp::option::serialize")]
    pub budget_override_expires_at: Option<NaiveDateTime>,
}

#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Deserialize, Serialize)]
pub struct CustomerMemberRow {
    pub customer_member_id: String,
    pub alias: Option<String>,
    pub spend: f64,
    pub budget: Option<Budget>,
    pub budget_override: Option<Budget>,
    #[serde(serialize_with = "crate::utc_timestamp::option::serialize")]
    pub budget_override_expires_at: Option<NaiveDateTime>,
    pub parent_org: CustomerOrgRow,
    pub teams: Vec<CustomerTeamRow>,
}

#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Deserialize, Serialize)]
pub struct CustomerPolicy {
    pub spend: f64,
    pub budget: Option<Budget>,
}

pub(super) async fn member(
    executor: impl PgExecutor<'_>,
    id: &str,
) -> Result<Option<CustomerMemberRow>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/customer_hierarchy/queries/member.sql", id)
            .fetch_optional(executor)
            .await?
            .map(|Json(row)| row),
    )
}

pub(super) async fn organizations(
    executor: impl PgExecutor<'_>,
    alias: &str,
) -> Result<Vec<CustomerOrgRow>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/customer_hierarchy/queries/organizations.sql", alias)
            .fetch_all(executor)
            .await?
            .into_iter()
            .map(|Json(row)| row)
            .collect(),
    )
}

pub(super) async fn team_policy(
    executor: impl PgExecutor<'_>,
    entity_id: &str,
) -> Result<Option<CustomerPolicy>, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/customer_hierarchy/queries/team_policy.sql", entity_id)
            .fetch_optional(executor)
            .await?
            .map(|row| CustomerPolicy {
                spend: row.spend,
                budget: row.budget.map(|Json(b)| b),
            }),
    )
}

pub(super) async fn organization_policy(
    executor: impl PgExecutor<'_>,
    entity_id: &str,
) -> Result<Option<CustomerPolicy>, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/customer_hierarchy/queries/organization_policy.sql",
        entity_id
    )
    .fetch_optional(executor)
    .await?
    .map(|row| CustomerPolicy {
        spend: row.spend,
        budget: row.budget.map(|Json(b)| b),
    }))
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::PgPool;

    use super::{member, organizations};
    use crate::test_support::{database_pool, insert_budget};

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn member_reads_its_organization_and_teams_with_budgets_in_membership_order(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_budget(&mut tx, "customer-default").await?;
        insert_budget(&mut tx, "customer-override").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::raw_sql(
            r#"
            INSERT INTO "LiteLLM_CustomerOrganizationTable"
                (customer_org_id, budget_id, created_by, updated_by)
            VALUES ('customer-org', 'customer-default', 'test', 'test');
            INSERT INTO "LiteLLM_CustomerTeamTable"
                (customer_team_id, parent_org_id, spend, budget_id, budget_override_id,
                 budget_override_expires_at, created_by, updated_by)
            VALUES ('customer-team-a', 'customer-org', 1.25, NULL, NULL, NULL, 'test', 'test'),
                   ('customer-team-b', 'customer-org', 2.5, 'customer-default',
                    'customer-override', '2026-11-20 12:30:00', 'test', 'test');
            INSERT INTO "LiteLLM_CustomerMemberTable"
                (customer_member_id, parent_org_id, parent_team_ids, budget_id, budget_override_id,
                 budget_override_expires_at, created_by, updated_by)
            VALUES ('customer-member', 'customer-org',
                    ARRAY['customer-team-b', 'missing-team', 'customer-team-a'],
                    'customer-default', 'customer-override', '2026-11-20 12:30:00', 'test', 'test'),
                   ('customer-member-without-teams', 'customer-org', '{}', NULL, NULL, NULL, 'test', 'test');
            "#,
        )
        .execute(&mut *tx)
        .await?;

        let team = super::team_policy(&mut *tx, "customer-team-b")
            .await?
            .ok_or("missing team")?;
        assert_eq!(team.spend, 2.5);
        assert_eq!(
            team.budget.ok_or("missing team budget")?.budget_id,
            "customer-default"
        );
        assert!(
            super::team_policy(&mut *tx, "customer-team-a")
                .await?
                .ok_or("missing team")?
                .budget
                .is_none()
        );
        let org = super::organization_policy(&mut *tx, "customer-org")
            .await?
            .ok_or("missing org")?;
        assert_eq!(
            org.budget.ok_or("missing org budget")?.budget_id,
            "customer-default"
        );
        assert!(
            super::organization_policy(&mut *tx, "missing")
                .await?
                .is_none()
        );
        let row = member(&mut *tx, "customer-member")
            .await?
            .ok_or("member missing")?;
        let sent = serde_json::to_value(&row)?;
        assert_eq!(
            (
                &sent["budget_override_expires_at"],
                &sent["teams"][0]["budget_override_expires_at"]
            ),
            (
                &serde_json::json!("2026-11-20T12:30:00+00:00"),
                &serde_json::json!("2026-11-20T12:30:00+00:00")
            )
        );
        assert_eq!(row.parent_org.customer_org_id, "customer-org");
        assert_eq!(
            row.parent_org
                .budget
                .ok_or("organization budget missing")?
                .budget_id,
            "customer-default"
        );
        assert_eq!(
            row.budget.ok_or("member budget missing")?.budget_id,
            "customer-default"
        );
        assert_eq!(
            row.budget_override
                .ok_or("member override missing")?
                .budget_id,
            "customer-override"
        );
        let [first, second] = row.teams.as_slice() else {
            return Err("expected two teams".into());
        };
        assert_eq!(first.customer_team_id, "customer-team-b");
        assert_eq!(first.spend, 2.5);
        assert_eq!(
            first
                .budget
                .as_ref()
                .ok_or("team budget missing")?
                .budget_id,
            "customer-default"
        );
        assert_eq!(
            first
                .budget_override
                .as_ref()
                .ok_or("team override missing")?
                .budget_id,
            "customer-override"
        );
        assert_eq!(
            first.budget_override_expires_at,
            row.budget_override_expires_at
        );
        assert!(row.budget_override_expires_at.is_some());
        assert_eq!(second.customer_team_id, "customer-team-a");
        assert!(second.budget.is_none());
        let without_teams = member(&mut *tx, "customer-member-without-teams")
            .await?
            .ok_or("member without teams missing")?;
        assert!(without_teams.teams.is_empty());
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn organizations_returns_up_to_two_matches_for_an_alias(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_budget(&mut tx, "customer-org-budget").await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(
            r#"
            INSERT INTO "LiteLLM_CustomerOrganizationTable"
                (customer_org_id, alias, spend, budget_id, created_by, updated_by)
            VALUES ('customer-org-1', 'shared-customer-alias', 12.5, 'customer-org-budget', 'test', 'test'),
                   ('customer-org-2', 'shared-customer-alias', 12.5, 'customer-org-budget', 'test', 'test'),
                   ('customer-org-3', 'shared-customer-alias', 12.5, 'customer-org-budget', 'test', 'test'),
                   ('customer-org-4', 'other-customer-alias', 0, NULL, 'test', 'test')
            "#,
        )
        .execute(&mut *tx)
        .await?;

        let rows = organizations(&mut *tx, "shared-customer-alias").await?;
        let [first, second] = rows.as_slice() else {
            return Err("expected two matches".into());
        };
        assert_ne!(first.customer_org_id, second.customer_org_id);
        assert_eq!(first.alias.as_deref(), Some("shared-customer-alias"));
        assert_eq!(second.alias.as_deref(), Some("shared-customer-alias"));
        assert_eq!(first.spend, 12.5);
        assert_eq!(
            first
                .budget
                .as_ref()
                .ok_or("organization budget missing")?
                .budget_id,
            "customer-org-budget"
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn missing_member_and_alias_return_no_matches(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        assert!(member(&pool, "missing-customer-member").await?.is_none());
        assert!(
            organizations(&pool, "missing-customer-alias")
                .await?
                .is_empty()
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn query_failures_are_not_reported_as_missing_matches(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        pool.close().await;
        assert!(member(&pool, "customer-member").await.is_err());
        assert!(organizations(&pool, "shared-customer-alias").await.is_err());
        Ok(())
    }
}
