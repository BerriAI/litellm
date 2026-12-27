pub(super) async fn record_by_customer_org_id_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/record_by_customer_org_id_with_budget.sql",
        customer_org_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_records_by_budget_template_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    budget_template_ids_has: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/count_records_by_budget_template_ids_has.sql",
        budget_template_ids_has
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn records_by_budget_id(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/records_by_budget_id.sql",
        budget_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_customer_org_id(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/record_by_customer_org_id.sql",
        customer_org_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_customer_org_id_with_apps(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/record_by_customer_org_id_with_apps.sql",
        customer_org_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_customer_org_id(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/delete_by_customer_org_id.sql",
        customer_org_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/customer_organization/queries/count_records.sql")
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn records_by_alias_take(
    executor: impl sqlx::PgExecutor<'_>,
    alias: Option<&str>,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/records_by_alias_take.sql",
        alias,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_budget_template_ids_has_some(
    executor: impl sqlx::PgExecutor<'_>,
    budget_template_ids_has_some: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/records_by_budget_template_ids_has_some.sql",
        budget_template_ids_has_some
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_budget_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/records_by_budget_id_in.sql",
        budget_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn conflicting_alias(
    executor: impl sqlx::PgExecutor<'_>,
    alias: &str,
    excluded: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/conflicting_alias.sql",
        alias,
        excluded
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn matching_count(
    executor: impl sqlx::PgExecutor<'_>,
    pattern: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/matching_count.sql",
        pattern
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn matching_page(
    executor: impl sqlx::PgExecutor<'_>,
    pattern: &str,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/matching_page.sql",
        pattern,
        skip,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn limit_capacity_lock_wait(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/customer_organization/queries/limit_capacity_lock_wait.sql")
        .execute(executor)
        .await?;
    Ok(())
}

pub(super) async fn lock_capacity(
    executor: impl sqlx::PgExecutor<'_>,
    lock_key: i64,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/customer_organization/queries/lock_capacity.sql",
        lock_key
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}

pub(super) async fn lock_scoped_capacity(
    executor: impl sqlx::PgExecutor<'_>,
    scope: &str,
    lock_key: i64,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/customer_organization/queries/lock_scoped_capacity.sql",
        scope,
        lock_key
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}

pub(super) async fn capacity_counts(
    executor: impl sqlx::PgExecutor<'_>,
    team_limit: i64,
    member_limit: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/capacity_counts.sql",
        team_limit,
        member_limit
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn member_counts(
    executor: impl sqlx::PgExecutor<'_>,
    organization_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/member_counts.sql",
        organization_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_organization(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/customer_organization/queries/lock_organization.sql",
        customer_org_id
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}

pub(super) async fn lock_member_parent(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/customer_organization/queries/lock_member_parent.sql",
        customer_member_id
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}

pub(super) async fn lock_identities(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!("src/customer_organization/queries/lock_identities.sql")
        .fetch_all(executor)
        .await?;
    Ok(())
}

pub(super) async fn lock_team_parent(
    executor: impl sqlx::PgExecutor<'_>,
    customer_team_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/customer_organization/queries/lock_team_parent.sql",
        customer_team_id
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}

pub(super) async fn insert_values(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/insert_values.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_values(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/change_values.sql",
        customer_org_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_customer_org_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/records_by_customer_org_id_in.sql",
        customer_org_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    customer_org_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/customer_organization/queries/increment_spend.sql",
        customer_org_id,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn rows_for_spend_reset(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_organization/queries/rows_for_spend_reset.sql",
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
        "src/customer_organization/queries/reset_linked_spend.sql",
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
    sqlx::query_file!(
        "src/customer_organization/queries/lock_reset_rows.sql",
        budget_ids
    )
    .fetch_all(executor)
    .await?;
    Ok(())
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
    async fn customer_organization_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let before = super::count_records_by_budget_template_ids_has(&mut *tx, &key).await?;
        let id = seed_record(
            &mut tx,
            r#"
                WITH budget_row AS (
                    INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "budget_id"
                ),
                customer_organization_row AS (
                    INSERT INTO "LiteLLM_CustomerOrganizationTable" (
                            "budget_template_ids", "budget_id", "customer_org_id", "created_by",
                            "updated_by"
                        )
                    VALUES (
                            ARRAY[$1::text], $1::text, $1::text, $1::text,
                            $1::text
                        )
                    RETURNING "customer_org_id"
                )
                SELECT "customer_org_id"::text FROM customer_organization_row
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::record_by_customer_org_id_with_budget(&mut *tx, &key).await?,
            "customer_org_id",
            &id,
        )?;
        assert_eq!(row["budget"]["budget_id"], key);
        assert!(
            super::record_by_customer_org_id_with_budget(&mut *tx, "missing")
                .await?
                .is_none()
        );
        assert_eq!(
            super::count_records_by_budget_template_ids_has(&mut *tx, &key).await?,
            before + 1
        );
        projected_record(
            super::records_by_budget_id(&mut *tx, &key).await?,
            "customer_org_id",
            &id,
        )?;
        assert!(
            super::records_by_budget_id(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        Ok(())
    }
}
