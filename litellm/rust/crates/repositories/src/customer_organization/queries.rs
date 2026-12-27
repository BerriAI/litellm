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
