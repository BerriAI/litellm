pub(super) async fn first_record_by_team_id_by_deleted_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_team/queries/first_record_by_team_id_by_deleted_at_desc.sql",
        team_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn archive_team(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_team/queries/archive_team.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn count_listed_archives(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_team/queries/count_listed_archives.sql",
        sqlx::types::Json(criteria) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn listed_archives(
    executor: impl sqlx::PgExecutor<'_>,
    criteria: &serde_json::value::RawValue,
    ordering: &[String],
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_team/queries/listed_archives.sql",
        sqlx::types::Json(criteria) as _,
        ordering,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn archive_teams(
    executor: impl sqlx::PgExecutor<'_>,
    rows: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/deleted_team/queries/archive_teams.sql",
        sqlx::types::Json(rows) as _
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
    async fn deleted_team_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(
            &mut tx,
            r#"
                INSERT INTO "LiteLLM_DeletedTeamTable" ("id", "team_id", "members_with_roles")
                VALUES ($1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "id"::text
            "#,
            &key,
        )
        .await?;
        let row = projected_record(
            super::first_record_by_team_id_by_deleted_at_desc(&mut *tx, &key).await?,
            "id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["members_with_roles"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::first_record_by_team_id_by_deleted_at_desc(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
