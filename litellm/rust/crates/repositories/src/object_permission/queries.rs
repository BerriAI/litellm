//! Reads one `LiteLLM_ObjectPermissionTable` row, the grants keys, teams, users, projects and end users point at.

use sqlx::PgExecutor;

use litellm_db::Error;

use crate::RawJson;

/// One `LiteLLM_ObjectPermissionTable` row. An array column that is NULL reads as an empty list, as
/// Prisma read it, whether the row comes from a query of its own or nested as JSON in another row.
#[serde_with::serde_as]
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Deserialize, serde::Serialize)]
pub struct ObjectPermission {
    pub object_permission_id: String,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub mcp_servers: Vec<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub mcp_access_groups: Vec<String>,
    pub mcp_tool_permissions: Option<RawJson>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub vector_stores: Vec<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub agents: Vec<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub agent_access_groups: Vec<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub models: Vec<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub blocked_tools: Vec<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub mcp_toolsets: Vec<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub search_tools: Vec<String>,
    pub mcp_tool_search_enabled: Option<bool>,
    pub mcp_tool_search_ranking: Option<String>,
    pub mcp_tool_search_embedding_model: Option<String>,
    #[serde_as(as = "serde_with::DefaultOnNull")]
    pub skills: Vec<String>,
    pub mcp_auth_profiles: Option<RawJson>,
}

pub(super) async fn find_object_permission(
    executor: impl PgExecutor<'_>,
    object_permission_id: &str,
) -> Result<Option<ObjectPermission>, Error> {
    Ok(sqlx::query_file_as!(
        ObjectPermission,
        "src/object_permission/queries/find_object_permission.sql",
        object_permission_id,
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn has_app_grants(
    executor: impl PgExecutor<'_>,
    object_permission_id: &str,
) -> Result<bool, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/has_app_grants.sql",
        object_permission_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn record_by_object_permission_id(
    executor: impl sqlx::PgExecutor<'_>,
    object_permission_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/record_by_object_permission_id.sql",
        object_permission_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/object_permission/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_blocked_tools_has_with_verification_tokens_and_teams(
    executor: impl sqlx::PgExecutor<'_>,
    blocked_tools_has: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/object_permission/queries/records_by_blocked_tools_has_with_verification_tokens_and_teams.sql", blocked_tools_has).fetch_all(executor).await?)
}

pub(super) async fn update_blocked_tools_by_object_permission_id(
    executor: impl sqlx::PgExecutor<'_>,
    object_permission_id: &str,
    blocked_tools: &[String],
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/update_blocked_tools_by_object_permission_id.sql",
        object_permission_id,
        blocked_tools
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn delete_by_object_permission_id(
    executor: impl sqlx::PgExecutor<'_>,
    object_permission_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/delete_by_object_permission_id.sql",
        object_permission_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_object_permission_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    object_permission_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/records_by_object_permission_id_in.sql",
        object_permission_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn lock_permission_for_agent_grant(
    executor: impl sqlx::PgExecutor<'_>,
    permission_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/lock_permission_for_agent_grant.sql",
        permission_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn create_agent_grant(
    executor: impl sqlx::PgExecutor<'_>,
    permission_id: &str,
    agent_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/object_permission/queries/create_agent_grant.sql",
        permission_id,
        agent_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn append_agent_grant(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
    permission_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/object_permission/queries/append_agent_grant.sql",
        agent_id,
        permission_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn create_permissions(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/object_permission/queries/create_permissions.sql",
        sqlx::types::Json(values) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn edit_permissions(
    executor: impl sqlx::PgExecutor<'_>,
    object_permission_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/object_permission/queries/edit_permissions.sql",
        object_permission_id,
        sqlx::types::Json(changes) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn permissions_for_agents(
    executor: impl sqlx::PgExecutor<'_>,
    agent_ids: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/permissions_for_agents.sql",
        agent_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn replace_agent_grants(
    executor: impl sqlx::PgExecutor<'_>,
    permission_id: &str,
    snapshot: &[String],
    translated: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/object_permission/queries/replace_agent_grants.sql",
        permission_id,
        snapshot,
        translated
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn insert_permission(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/insert_permission.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn change_permission(
    executor: impl sqlx::PgExecutor<'_>,
    object_permission_id: &str,
    changes: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/change_permission.sql",
        object_permission_id,
        sqlx::types::Json(changes) as _
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn upsert_permission(
    executor: impl sqlx::PgExecutor<'_>,
    insert_values: &serde_json::value::RawValue,
    changes: &serde_json::value::RawValue,
) -> Result<crate::RawJson, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/object_permission/queries/upsert_permission.sql",
        sqlx::types::Json(insert_values) as _,
        sqlx::types::Json(changes) as _
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn write_profile_grants(
    executor: impl sqlx::PgExecutor<'_>,
    grants: &serde_json::value::RawValue,
    permission_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/object_permission/queries/write_profile_grants.sql",
        sqlx::types::Json(grants) as _,
        permission_id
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

    use super::{ObjectPermission, find_object_permission, has_app_grants};
    use crate::test_support::database_pool;

    #[rstest]
    fn a_null_array_nested_as_json_reads_as_an_empty_list() {
        let permission: ObjectPermission = serde_json::from_str(
            r#"{"object_permission_id": "p", "mcp_servers": null, "mcp_access_groups": null,
                "mcp_tool_permissions": null, "vector_stores": null, "agents": null,
                "agent_access_groups": null, "models": ["m"], "blocked_tools": null,
                "mcp_toolsets": null, "search_tools": null, "mcp_tool_search_enabled": null,
                "skills": null, "apps": []}"#,
        )
        .unwrap();

        assert_eq!(
            (
                permission.models,
                permission.mcp_toolsets,
                permission.skills
            ),
            (vec!["m".to_owned()], Vec::new(), Vec::new())
        );
    }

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
            INSERT INTO "LiteLLM_ObjectPermissionTable"
                (object_permission_id, mcp_servers, mcp_access_groups, mcp_tool_permissions, vector_stores,
                 agents, agent_access_groups, models, blocked_tools, mcp_toolsets, search_tools,
                 mcp_tool_search_enabled, mcp_tool_search_ranking, mcp_tool_search_embedding_model, skills,
                 mcp_auth_profiles, apps)
            VALUES ('perm-full', '{s1,s2}', '{g1}', '{"s1": ["t1"]}', '{v1}', '{a1}', '{ag1}', '{m1}', '{bt}',
                    '{ts}', '{st}', true, 'embedding', 'emb', '{sk}', '{"s1":"Build"}', '{chat}')
            "#,
        )
        .execute(&mut *tx)
        .await?;

        assert!(has_app_grants(&mut *tx, "perm-full").await?);
        assert!(!has_app_grants(&mut *tx, "perm-missing").await?);
        let found = find_object_permission(&mut *tx, "perm-full")
            .await?
            .ok_or("row missing")?;

        assert_eq!(
            serde_json::to_value(&found)?,
            serde_json::json!({
                "object_permission_id": "perm-full",
                "mcp_servers": ["s1", "s2"],
                "mcp_access_groups": ["g1"],
                "mcp_tool_permissions": {"s1": ["t1"]},
                "vector_stores": ["v1"],
                "agents": ["a1"],
                "agent_access_groups": ["ag1"],
                "models": ["m1"],
                "blocked_tools": ["bt"],
                "mcp_toolsets": ["ts"],
                "search_tools": ["st"],
                "mcp_tool_search_enabled": true,
                "mcp_tool_search_ranking": "embedding",
                "mcp_tool_search_embedding_model": "emb",
                "skills": ["sk"],
                "mcp_auth_profiles": {"s1": "Build"},
            })
        );
        Ok(())
    }

    #[rstest]
    #[case::null(None)]
    #[case::empty_map(Some("{}"))]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn null_lists_read_as_empty_and_empty_grants_as_null(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] grants: Option<&str>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        sqlx::query(
            r#"
            INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, models, skills, mcp_auth_profiles)
            VALUES ('perm-null', NULL, NULL, NULL, $1::text::jsonb)
            "#,
        )
        .bind(grants)
        .execute(&mut *tx)
        .await?;

        assert!(!has_app_grants(&mut *tx, "perm-null").await?);
        let found = find_object_permission(&mut *tx, "perm-null")
            .await?
            .ok_or("row missing")?;

        assert_eq!(
            serde_json::to_value(&found)?.get("mcp_auth_profiles"),
            Some(&serde_json::Value::Null)
        );
        assert_eq!(
            (found.mcp_servers, found.models, found.skills),
            (vec![], vec![], vec![])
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
        assert!(
            find_object_permission(&pool, "perm-missing")
                .await?
                .is_none()
        );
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
    async fn object_permission_reads_return_the_seeded_record_and_exclude_other_keys(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        let mut tx = database_pool?.begin().await?;
        let key = uuid::Uuid::new_v4().to_string();
        let id = seed_record(&mut tx, r#"
                WITH object_permission_row AS (
                    INSERT INTO "LiteLLM_ObjectPermissionTable" ("object_permission_id", "mcp_tool_permissions", "blocked_tools")
                    VALUES ($1::text, '{"text":"A, 한","values":[null,2]}'::jsonb, ARRAY[$1::text])
                    RETURNING "object_permission_id"
                ),
                key_lookup_row AS (
                    INSERT INTO "LiteLLM_VerificationToken" ("key_id", "token", "object_permission_id")
                    VALUES ($1::text, $1::text, $1::text)
                    RETURNING "key_id"
                ),
                team_row AS (
                    INSERT INTO "LiteLLM_TeamTable" ("team_id", "object_permission_id")
                    VALUES ($1::text, $1::text)
                    RETURNING "team_id"
                )
                SELECT "object_permission_id"::text FROM object_permission_row
            "#, &key).await?;
        let row = projected_record(
            super::record_by_object_permission_id(&mut *tx, &key).await?,
            "object_permission_id",
            &id,
        )?;
        let data: serde_json::Value = serde_json::from_str(
            row["mcp_tool_permissions"]
                .as_str()
                .ok_or("expected a JSON string")?,
        )?;
        assert_eq!(data, serde_json::json!({"text":"A, 한","values":[null,2]}));
        assert!(
            super::record_by_object_permission_id(&mut *tx, "missing")
                .await?
                .is_none()
        );
        projected_record(super::records(&mut *tx).await?, "object_permission_id", &id)?;
        let row = projected_record(
            super::records_by_blocked_tools_has_with_verification_tokens_and_teams(&mut *tx, &key)
                .await?,
            "object_permission_id",
            &id,
        )?;
        assert_eq!(row["verification_tokens"][0]["key_id"], key);
        assert_eq!(row["teams"][0]["team_id"], key);
        assert!(
            super::records_by_blocked_tools_has_with_verification_tokens_and_teams(
                &mut *tx, "missing"
            )
            .await?
            .is_empty()
        );
        Ok(())
    }
}
