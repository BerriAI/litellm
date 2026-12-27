pub(super) async fn records_with_team(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/model/queries/records_with_team.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn update_model_aliases_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: i32,
    model_aliases: Option<&serde_json::value::RawValue>,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/model/queries/update_model_aliases_by_id.sql",
        id_value,
        model_aliases.map(sqlx::types::Json) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn create_team_aliases(
    executor: impl sqlx::PgExecutor<'_>,
    aliases: &str,
    author: &str,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/model/queries/create_team_aliases.sql", aliases, author)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn upsert_team_aliases(
    executor: impl sqlx::PgExecutor<'_>,
    aliases: &str,
    author: &str,
    model_id: i32,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/model/queries/upsert_team_aliases.sql",
        aliases,
        author,
        model_id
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
    async fn model_reads_return_the_seeded_record(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                WITH model_row AS (
                    INSERT INTO "LiteLLM_ModelTable" ("aliases", "created_by", "updated_by")
                    VALUES ('{"text":"A, 한","values":[null,2]}'::jsonb, $1::text, $1::text)
                    RETURNING "id"
                ),
                team_row AS (
                    INSERT INTO "LiteLLM_TeamTable" ("team_id", "model_id")
                    VALUES ($1::text, (SELECT id FROM model_row))
                    RETURNING "team_id"
                )
                SELECT "id"::text FROM model_row
            "#,
            &key,
        )
        .await?;
        let row = projected_record(super::records_with_team(&mut *tx).await?, "id", &id)?;
        let data: serde_json::Value = serde_json::from_str(
            row["model_aliases"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert_eq!(row["team"]["team_id"], key);
        Ok(())
    }
}
