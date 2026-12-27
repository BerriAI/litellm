pub(super) async fn records_by_parent_team_ids_has_some(
    executor: impl sqlx::PgExecutor<'_>,
    parent_team_ids_has_some: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_parent_team_ids_has_some.sql",
        parent_team_ids_has_some
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_customer_member_id(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/record_by_customer_member_id.sql",
        customer_member_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_customer_member_id_with_budget_and_budget_override(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/customer_member/queries/record_by_customer_member_id_with_budget_and_budget_override.sql", customer_member_id).fetch_optional(executor).await?)
}

pub(super) async fn record_by_customer_member_id_with_apps(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/record_by_customer_member_id_with_apps.sql",
        customer_member_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_customer_member_id_in_with_budgets(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_customer_member_id_in_with_budgets.sql",
        customer_member_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn count_records_by_parent_org_id(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/count_records_by_parent_org_id.sql",
        parent_org_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn delete_ids(
    executor: impl sqlx::PgExecutor<'_>,
    ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/customer_member/queries/delete_ids.sql", ids)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn delete_by_customer_member_id(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/delete_by_customer_member_id.sql",
        customer_member_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_records_by_parent_team_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    parent_team_ids_has: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/count_records_by_parent_team_ids_has.sql",
        parent_team_ids_has
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn count_records_by_budget_id(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/count_records_by_budget_id.sql",
        budget_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn records_by_parent_team_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    parent_team_ids_has: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_parent_team_ids_has.sql",
        parent_team_ids_has
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_parent_org_id(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_parent_org_id.sql",
        parent_org_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_parent_org_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_parent_org_id_in.sql",
        parent_org_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_budget_id(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_budget_id.sql",
        budget_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn members_to_delete(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: Option<&str>,
    teams: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/members_to_delete.sql",
        organization_id,
        teams,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn matching_count(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: Option<&str>,
    parent_team_id: Option<&str>,
    pattern: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/matching_count.sql",
        parent_org_id,
        parent_team_id,
        pattern
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn matching_page(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: Option<&str>,
    parent_team_id: Option<&str>,
    pattern: &str,
    skip: i64,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/matching_page.sql",
        parent_org_id,
        parent_team_id,
        pattern,
        skip,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_member(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/customer_member/queries/lock_member.sql",
        customer_member_id
    )
    .fetch_all(executor)
    .await?;
    Ok(())
}

pub(super) async fn sort_candidates(
    executor: impl sqlx::PgExecutor<'_>,
    parent_org_id: Option<&str>,
    parent_team_id: Option<&str>,
    pattern: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/sort_candidates.sql",
        parent_org_id,
        parent_team_id,
        pattern
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn insert_values(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/insert_values.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_values(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/change_values.sql",
        customer_member_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn count_budgets_in(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id_in: &[String],
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/count_budgets_in.sql",
        budget_id_in
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn affected_by_budget(
    executor: impl sqlx::PgExecutor<'_>,
    budget_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/affected_by_budget.sql",
        budget_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_customer_member_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/records_by_customer_member_id_in.sql",
        customer_member_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/customer_member/queries/increment_spend.sql",
        customer_member_id,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn reset_window_spend(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/customer_member/queries/reset_window_spend.sql",
        sqlx::types::Json(rows) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn customer_reset_page(
    executor: impl sqlx::PgExecutor<'_>,
    budget_ids: &[String],
    now: chrono::DateTime<chrono::Utc>,
    cursor: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/customer_reset_page.sql",
        budget_ids,
        now,
        cursor,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn affected_members_page(
    executor: impl sqlx::PgExecutor<'_>,
    cursor: Option<&str>,
    teams: bool,
    identities: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/affected_members_page.sql",
        cursor,
        teams,
        identities,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn budget_alert_details(
    executor: impl sqlx::PgExecutor<'_>,
    customer_member_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/customer_member/queries/budget_alert_details.sql",
        customer_member_id
    )
    .fetch_optional(executor)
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
    async fn customer_member_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                WITH customer_organization_row AS (
                    INSERT INTO "LiteLLM_CustomerOrganizationTable" ("customer_org_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "customer_org_id"
                ),
                customer_member_row AS (
                    INSERT INTO "LiteLLM_CustomerMemberTable" (
                            "customer_member_id", "parent_org_id", "parent_team_ids", "created_by",
                            "updated_by"
                        )
                    VALUES (
                            $1::text, $1::text, ARRAY[$1::text], $1::text,
                            $1::text
                        )
                    RETURNING "customer_member_id"
                )
                SELECT "customer_member_id"::text FROM customer_member_row
            "#, &key).await?;
        projected_record(
            super::records_by_parent_team_ids_has_some(&mut *tx, std::slice::from_ref(&key))
                .await?,
            "customer_member_id",
            &id,
        )?;
        assert!(
            super::records_by_parent_team_ids_has_some(&mut *tx, &[])
                .await?
                .is_empty()
        );
        Ok(())
    }
}
