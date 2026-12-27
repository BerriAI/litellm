pub(super) async fn records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/records_by_user_id.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/records_by_user_id_in.sql",
        user_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_and_user_role(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    user_role: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/records_by_user_id_and_user_role.sql",
        user_id,
        user_role
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id_and_organization_id_and_user_role(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    organization_id: &str,
    user_role: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/organization_membership/queries/records_by_user_id_and_organization_id_and_user_role.sql", user_id, organization_id, user_role).fetch_all(executor).await?)
}

pub(super) async fn delete_by_user_id_and_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/delete_by_user_id_and_organization_id.sql",
        user_id,
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_user_role_by_user_id_and_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    organization_id: &str,
    user_role: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/update_user_role_by_user_id_and_organization_id.sql",
        user_id,
        organization_id,
        user_role
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn update_budget_id_by_user_id_and_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    organization_id: &str,
    budget_id: Option<&str>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/update_budget_id_by_user_id_and_organization_id.sql",
        user_id,
        organization_id,
        budget_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_user_id_and_organization_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/record_by_user_id_and_organization_id.sql",
        user_id,
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_organization_id_and_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
    user_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/records_by_organization_id_and_user_id_in.sql",
        organization_id,
        user_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_user_id_and_organization_id_with_budget(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    organization_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/record_by_user_id_and_organization_id_with_budget.sql",
        user_id,
        organization_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
    user_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization_membership/queries/increment_spend.sql",
        organization_id,
        user_id,
        cost
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn lock_organization_members(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/lock_organization_members.sql",
        organization_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn delete_for_organization(
    executor: impl sqlx::PgExecutor<'_>,
    organization_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization_membership/queries/delete_for_organization.sql",
        organization_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn insert_membership(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/organization_membership/queries/insert_membership.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn delete_rows_by_user_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/organization_membership/queries/delete_rows_by_user_id_in.sql",
        user_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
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
    async fn organization_membership_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                WITH user_row AS (
                    INSERT INTO "LiteLLM_UserTable" ("user_id")
                    VALUES ($1::text)
                    RETURNING "user_id"
                ),
                budget_row AS (
                    INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "budget_id"
                ),
                organization_row AS (
                    INSERT INTO "LiteLLM_OrganizationTable" (
                            "organization_id", "organization_alias", "budget_id", "created_by",
                            "updated_by"
                        )
                    VALUES (
                            $1::text, $1::text, $1::text, $1::text,
                            $1::text
                        )
                    RETURNING "organization_id"
                ),
                organization_membership_row AS (
                    INSERT INTO "LiteLLM_OrganizationMembership" ("user_id", "organization_id", "user_role")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "user_id"
                )
                SELECT "user_id"::text FROM organization_membership_row
            "#, &key).await?;
        projected_record(
            super::records_by_user_id(&mut *tx, &key).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::records_by_user_id(&mut *tx, "missing")
                .await?
                .is_empty()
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
        projected_record(
            super::records_by_user_id_and_user_role(&mut *tx, &key, &key).await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::records_by_user_id_and_user_role(&mut *tx, "missing", &key)
                .await?
                .is_empty()
        );
        projected_record(
            super::records_by_user_id_and_organization_id_and_user_role(&mut *tx, &key, &key, &key)
                .await?,
            "user_id",
            &id,
        )?;
        assert!(
            super::records_by_user_id_and_organization_id_and_user_role(
                &mut *tx, "missing", &key, &key
            )
            .await?
            .is_empty()
        );
        Ok(())
    }
}
