pub(super) async fn record_by_skill_id(
    executor: impl sqlx::PgExecutor<'_>,
    skill_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/skills/queries/record_by_skill_id.sql", skill_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn delete_by_skill_id(
    executor: impl sqlx::PgExecutor<'_>,
    skill_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/skills/queries/delete_by_skill_id.sql", skill_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn create_skill(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
    file_content: Option<&[u8]>,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skills/queries/create_skill.sql",
        sqlx::types::Json(values) as _,
        file_content
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn skills_by_creators(
    executor: impl sqlx::PgExecutor<'_>,
    owners: Option<&[String]>,
    skip: Option<i64>,
    take: Option<i64>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/skills/queries/skills_by_creators.sql",
        owners,
        skip,
        take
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
    async fn skills_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_SkillsTable" ("skill_id", "file_content", "metadata")
                VALUES ($1::text, decode('f900', 'hex'), '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "skill_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_skill_id(&mut *tx, &key).await?,
            "skill_id",
            &id,
        )?;
        assert_eq!(row["file_content"], "+QA=");
        let data: serde_json::Value =
            serde_json::from_str(row["metadata"].as_str().ok_or("expected a JSON string")?)?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_skill_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
