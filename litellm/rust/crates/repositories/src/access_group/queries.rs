//! Reads one `LiteLLM_AccessGroupTable` row, the access object that bundles models, MCP servers, agents,
//! skills and vector stores and assigns them to teams and keys.

use chrono::NaiveDateTime;
use sqlx::PgExecutor;

use litellm_db::Error;

use crate::{RawJson, utc_timestamp};

/// One `LiteLLM_AccessGroupTable` row.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct AccessGroup {
    access_group_id: String,
    access_group_name: String,
    description: Option<String>,
    access_model_names: Vec<String>,
    access_mcp_server_ids: Vec<String>,
    mcp_tool_permissions: Option<RawJson>,
    access_agent_ids: Vec<String>,
    access_skill_names: Vec<String>,
    access_vector_store_ids: Vec<String>,
    assigned_team_ids: Vec<String>,
    assigned_key_ids: Vec<String>,
    #[serde(with = "utc_timestamp")]
    created_at: NaiveDateTime,
    created_by: Option<String>,
    #[serde(with = "utc_timestamp")]
    updated_at: NaiveDateTime,
    updated_by: Option<String>,
}

pub(super) async fn find_access_group(
    executor: impl PgExecutor<'_>,
    access_group_id: &str,
) -> Result<Option<AccessGroup>, Error> {
    Ok(sqlx::query_file_as!(
        AccessGroup,
        "src/access_group/queries/find_access_group.sql",
        access_group_id,
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_access_group_id(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/record_by_access_group_id.sql",
        access_group_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/access_group/queries/records_by_created_at_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_access_group_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/records_by_access_group_id_in.sql",
        access_group_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_access_group_name(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/record_by_access_group_name.sql",
        access_group_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn existing_groups(
    executor: impl sqlx::PgExecutor<'_>,
    group_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/access_group/queries/existing_groups.sql", group_ids)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn drop_model_name(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/access_group/queries/drop_model_name.sql", model_name)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn replace_model_name(
    executor: impl sqlx::PgExecutor<'_>,
    previous: &str,
    replacement: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/replace_model_name.sql",
        previous,
        replacement
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn add_model_name(
    executor: impl sqlx::PgExecutor<'_>,
    previous: &str,
    replacement: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/add_model_name.sql",
        previous,
        replacement
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn drop_agent(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/access_group/queries/drop_agent.sql", agent_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn drop_mcp_server(
    executor: impl sqlx::PgExecutor<'_>,
    identifiers: &[String],
    empty_marker: &str,
) -> Result<Vec<String>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/drop_mcp_server.sql",
        identifiers,
        empty_marker
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn conflicting_group_name(
    executor: impl sqlx::PgExecutor<'_>,
    group_id: &str,
    name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/conflicting_group_name.sql",
        group_id,
        name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_changed_teams(
    executor: impl sqlx::PgExecutor<'_>,
    requested: &[String],
    group_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/lock_changed_teams.sql",
        requested,
        group_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn pin_group_assignment(
    executor: impl sqlx::PgExecutor<'_>,
    group_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/pin_group_assignment.sql",
        group_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn insert_group(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/insert_group.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn delete_group(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/access_group/queries/delete_group.sql", access_group_id)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}

pub(super) async fn change_group(
    executor: impl sqlx::PgExecutor<'_>,
    access_group_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/change_group.sql",
        access_group_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn register_new_key(
    executor: impl sqlx::PgExecutor<'_>,
    key_token: &str,
    group_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/register_new_key.sql",
        key_token,
        group_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn assign_key(
    executor: impl sqlx::PgExecutor<'_>,
    key_token: &str,
    group_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/assign_key.sql",
        key_token,
        group_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn unassign_key(
    executor: impl sqlx::PgExecutor<'_>,
    key_token: &str,
    group_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/unassign_key.sql",
        key_token,
        group_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn repoint_key(
    executor: impl sqlx::PgExecutor<'_>,
    previous_token: &str,
    new_token: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/repoint_key.sql",
        previous_token,
        new_token
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn affected_team_groups(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    desired: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/affected_team_groups.sql",
        team_id,
        desired
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_changed_groups(
    executor: impl sqlx::PgExecutor<'_>,
    group_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/access_group/queries/lock_changed_groups.sql",
        group_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn attach_team(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    group_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/access_group/queries/attach_team.sql",
        team_id,
        group_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn detach_group_team(
    executor: impl sqlx::PgExecutor<'_>,
    team_id: &str,
    group_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/access_group/queries/detach_group_team.sql",
        team_id,
        group_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::PgPool;

    use super::find_access_group;
    use crate::test_support::database_pool;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_every_column(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(
            r#"
            INSERT INTO "LiteLLM_AccessGroupTable"
                (access_group_id, access_group_name, description, access_model_names, access_mcp_server_ids,
                 mcp_tool_permissions, access_agent_ids, access_skill_names, access_vector_store_ids,
                 assigned_team_ids, assigned_key_ids, created_at, created_by, updated_at, updated_by)
            VALUES ('ag-full', 'group-full', 'desc', '{m1}', '{s1}', '{"s1": ["t1"]}', '{a1}', '{sk1}', '{v1}',
                    '{team1}', '{key1}', '2026-01-02 03:04:05.678', 'creator', '2026-02-03 04:05:06.789', NULL)
            "#,
        )
        .execute(&mut *tx)
        .await?;

        let found = find_access_group(&mut *tx, "ag-full")
            .await?
            .ok_or("row missing")?;

        assert_eq!(
            serde_json::to_value(&found)?,
            serde_json::json!({
                "access_group_id": "ag-full",
                "access_group_name": "group-full",
                "description": "desc",
                "access_model_names": ["m1"],
                "access_mcp_server_ids": ["s1"],
                "mcp_tool_permissions": {"s1": ["t1"]},
                "access_agent_ids": ["a1"],
                "access_skill_names": ["sk1"],
                "access_vector_store_ids": ["v1"],
                "assigned_team_ids": ["team1"],
                "assigned_key_ids": ["key1"],
                "created_at": "2026-01-02T03:04:05.678+00:00",
                "created_by": "creator",
                "updated_at": "2026-02-03T04:05:06.789+00:00",
                "updated_by": null,
            })
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn missing_row_is_none(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        assert!(find_access_group(&pool, "ag-missing").await?.is_none());
        Ok(())
    }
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
    async fn access_group_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                INSERT INTO "LiteLLM_AccessGroupTable" ("access_group_id", "access_group_name", "mcp_tool_permissions")
                VALUES ($1::text, $1::text, '{"text":"A, 한","values":[null,2]}'::jsonb)
                RETURNING "access_group_id"::text
            "#, &key).await?;
        let row = projected_record(
            super::record_by_access_group_id(&mut *tx, &key).await?,
            "access_group_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["mcp_tool_permissions"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_access_group_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(
            super::records_by_created_at_desc(&mut *tx).await?,
            "access_group_id",
            &id,
        )?;
        projected_record(
            super::records_by_access_group_id_in(&mut *tx, std::slice::from_ref(&key)).await?,
            "access_group_id",
            &id,
        )?;
        assert!(
            super::records_by_access_group_id_in(&mut *tx, &[])
                .await?
                .is_empty()
        );
        projected_record(
            super::record_by_access_group_name(&mut *tx, &key).await?,
            "access_group_id",
            &id,
        )?;
        assert!(
            super::record_by_access_group_name(&mut *tx, "missing")
                .await?
                .is_none()
        );
        Ok(())
    }
}
