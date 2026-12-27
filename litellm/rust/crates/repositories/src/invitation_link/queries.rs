pub(super) async fn records_by_user_id_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/invitation_link/queries/records_by_user_id_by_created_at_desc.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/invitation_link/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn delete_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/invitation_link/queries/delete_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn first_record_by_user_id_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/invitation_link/queries/first_record_by_user_id_by_created_at_desc.sql",
        user_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_invitation(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/invitation_link/queries/insert_invitation.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn release_onboarding_claim(
    executor: impl sqlx::PgExecutor<'_>,
    invite: &str,
    updated_at: chrono::DateTime<chrono::Utc>,
    updated_by: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/invitation_link/queries/release_onboarding_claim.sql",
        invite,
        updated_at,
        updated_by
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn claim_onboarding_link(
    executor: impl sqlx::PgExecutor<'_>,
    invite: &str,
    expires: chrono::DateTime<chrono::Utc>,
    updated_at: chrono::DateTime<chrono::Utc>,
    updated_by: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/invitation_link/queries/claim_onboarding_link.sql",
        invite,
        expires,
        updated_at,
        updated_by
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn complete_onboarding(
    executor: impl sqlx::PgExecutor<'_>,
    invite: &str,
    accepted_at: chrono::DateTime<chrono::Utc>,
    updated_by: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/invitation_link/queries/complete_onboarding.sql",
        invite,
        accepted_at,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn set_invitation_acceptance(
    executor: impl sqlx::PgExecutor<'_>,
    invite: &str,
    accepted: bool,
    accepted_at: chrono::DateTime<chrono::Utc>,
    updated_by: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/invitation_link/queries/set_invitation_acceptance.sql",
        invite,
        accepted,
        accepted_at,
        updated_by
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn remove_user_invitations(
    executor: impl sqlx::PgExecutor<'_>,
    user_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/invitation_link/queries/remove_user_invitations.sql",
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
    async fn invitation_link_reads_return_the_seeded_record_and_exclude_other_keys(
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
                invitation_link_row AS (
                    INSERT INTO "LiteLLM_InvitationLink" (
                            "id", "user_id", "expires_at", "created_at",
                            "created_by", "updated_at", "updated_by"
                        )
                    VALUES (
                            $1::text, $1::text, TIMESTAMP '2026-01-02 10:11:12.345', TIMESTAMP '2026-01-02 10:11:12.345',
                            $1::text, TIMESTAMP '2026-01-02 10:11:12.345', $1::text
                        )
                    RETURNING "id"
                )
                SELECT "id"::text FROM invitation_link_row
            "#, &key).await?;
        projected_record(
            super::records_by_user_id_by_created_at_desc(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        assert!(
            super::records_by_user_id_by_created_at_desc(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        projected_record(super::record_by_id(&mut *tx, &key).await?, "id", &id)?;
        assert!(super::record_by_id(&mut *tx, "missing").await?.is_none());
        Ok(())
    }
}
