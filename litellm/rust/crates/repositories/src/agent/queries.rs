pub(super) async fn records_with_object_permission_and_identity_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/records_with_object_permission_and_identity_by_created_at_desc.sql"
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_agent_id_with_identity(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/record_by_agent_id_with_identity.sql",
        agent_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_by(
    executor: impl sqlx::PgExecutor<'_>,
    created_by: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/records_by_created_by.sql", created_by)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_agent_id_with_object_permission_and_identity(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/record_by_agent_id_with_object_permission_and_identity.sql",
        agent_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_agent_id(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/record_by_agent_id.sql", agent_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_agent_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/records_by_agent_id_in.sql", agent_id_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/agent/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn record_by_agent_name_with_object_permission_and_identity(
    executor: impl sqlx::PgExecutor<'_>,
    agent_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/record_by_agent_name_with_object_permission_and_identity.sql",
        agent_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn read_agent_version(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/read_agent_version.sql", agent_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_agent_version(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/lock_agent_version.sql", agent_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn lock_agent_id(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/lock_agent_id.sql", agent_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn set_agent_version(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    version: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/agent/queries/set_agent_version.sql", agent_id, version)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn stored_agent_versions(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/stored_agent_versions.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn agents_for_access_groups(
    executor: impl sqlx::PgExecutor<'_>,
    groups: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/agents_for_access_groups.sql", groups)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn current_version(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/current_version.sql", agent_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn create_agent(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/create_agent.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn edit_agent(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/edit_agent.sql",
        agent_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_agent(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/delete_agent.sql", agent_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn increment_spend(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    cost: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/agent/queries/increment_spend.sql", agent_id, cost)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn agents_in_group(
    executor: impl sqlx::PgExecutor<'_>,
    group_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/agents_in_group.sql", group_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn replace_agent_groups(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/replace_agent_groups.sql",
        agent_id,
        sqlx::types::Json(changes) as _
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
    async fn agent_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                WITH object_permission_row AS (
                    INSERT INTO "LiteLLM_ObjectPermissionTable" ("object_permission_id")
                    VALUES ($1::text)
                    RETURNING "object_permission_id"
                ),
                agent_row AS (
                    INSERT INTO "LiteLLM_AgentsTable" (
                            "agent_id", "agent_name", "agent_card_params", "object_permission_id",
                            "created_by", "updated_by"
                        )
                    VALUES (
                            $1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, $1::text,
                            $1::text, $1::text
                        )
                    RETURNING "agent_id"
                ),
                agent_identity_row AS (
                    INSERT INTO "LiteLLM_AgentIdentity" (
                            "agent_id", "provider", "issuer", "tenant_id",
                            "client_id", "revision"
                        )
                    VALUES (
                            $1::text, $1::text, $1::text, $1::text,
                            $1::text, $1::text
                        )
                    RETURNING "agent_id"
                )
                SELECT "agent_id"::text FROM agent_row
            "#, &key).await?;
        let row = projected_record(
            super::records_with_object_permission_and_identity_by_created_at_desc(&mut *tx).await?,
            "agent_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["agent_card_params"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        assert_eq!(row["identity"]["agent_id"], key);
        let row = projected_record(
            super::record_by_agent_id_with_identity(&mut *tx, &key).await?,
            "agent_id",
            &id,
        )?;
        assert_eq!(row["identity"]["agent_id"], key);
        assert!(
            super::record_by_agent_id_with_identity(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_created_by(&mut *tx, &key).await?,
            "agent_id",
            &id,
        )?;
        assert!(
            super::records_by_created_by(&mut *tx, "missing")
                .await?
                .is_empty()
        );
        let row = projected_record(
            super::record_by_agent_id_with_object_permission_and_identity(&mut *tx, &key).await?,
            "agent_id",
            &id,
        )?;
        assert_eq!(row["object_permission"]["object_permission_id"], key);
        assert_eq!(row["identity"]["agent_id"], key);
        assert!(
            super::record_by_agent_id_with_object_permission_and_identity(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::record_by_agent_id(&mut *tx, &key).await?,
            "agent_id",
            &id,
        )?;
        assert!(
            super::record_by_agent_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_agent_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "agent_id",
            &id,
        )?;
        assert!(
            super::records_by_agent_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(super::records(&mut *tx).await?, "agent_id", &id)?;
        Ok(())
    }
}
