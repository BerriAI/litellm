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
