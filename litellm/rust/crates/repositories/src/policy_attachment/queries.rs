pub(super) async fn record_by_attachment_id(
    executor: impl sqlx::PgExecutor<'_>,
    attachment_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy_attachment/queries/record_by_attachment_id.sql",
        attachment_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/policy_attachment/queries/records_by_created_at_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn delete_by_attachment_id(
    executor: impl sqlx::PgExecutor<'_>,
    attachment_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy_attachment/queries/delete_by_attachment_id.sql",
        attachment_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn insert_attachment(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/policy_attachment/queries/insert_attachment.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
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
    async fn policy_attachment_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_PolicyAttachmentTable" ("attachment_id", "policy_name")
                VALUES ($1::text, $1::text)
                RETURNING "attachment_id"::text
            "#,
            &key,
        )
        .await?;
        projected_record(
            super::record_by_attachment_id(&mut *tx, &key).await?,
            "attachment_id",
            &id,
        )?;
        assert!(
            super::record_by_attachment_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_created_at_desc(&mut *tx).await?,
            "attachment_id",
            &id,
        )?;
        Ok(())
    }
}
