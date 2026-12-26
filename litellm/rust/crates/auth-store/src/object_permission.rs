//! An object permission as the auth cache holds it, nested in the key, team or end user that
//! points at it.

use std::sync::Arc;

use litellm_python_compat::json;
use litellm_redis_store::auth_cache::{ObjectPermissionEntry, ProfileGrants};
use litellm_repositories::{ObjectPermission, ObjectPermissionRepository, RawJson, Side};

use crate::{Error, column::nullable, error::within};

/// The object permission an object points at, read as `get_object_permission` nests it.
pub(crate) struct ObjectPermissions(Arc<ObjectPermissionRepository>);

impl ObjectPermissions {
    pub(crate) fn new(repository: Arc<ObjectPermissionRepository>) -> Self {
        Self(repository)
    }

    /// The permission `id` names, or `None` for no id or no row. A row that cannot be read, or
    /// that the model would refuse, leaves a replica read without it, so one bad permission never
    /// takes down the object that points at it, and fails a writer read.
    pub(crate) async fn find_object_permission(
        &self,
        id: Option<&str>,
        side: Side,
    ) -> Result<Option<ObjectPermissionEntry>, Error> {
        let Some(id) = id.filter(|id| !id.is_empty()) else {
            return Ok(None);
        };
        match (self.read(id, side).await, side) {
            (Ok(permission), _) => Ok(permission),
            (Err(error), Side::Writer) => Err(error),
            (Err(error), Side::Read) => {
                tracing::debug!(
                    error = %litellm_error::Report::new(&error),
                    "an object permission was not loaded"
                );
                Ok(None)
            }
        }
    }

    async fn read(&self, id: &str, side: Side) -> Result<Option<ObjectPermissionEntry>, Error> {
        self.0
            .find_by_object_permission_id(id, side)
            .await?
            .map(object_permission_entry)
            .transpose()
            .map_err(within("object_permission"))
    }
}

/// What `LiteLLM_ObjectPermissionTable.model_dump(mode="json")` holds for `row`, or the column the
/// model would refuse the row for. The repository reads leave out the `apps` and `services` columns,
/// so the model's default stands for them.
pub(crate) fn object_permission_entry(
    row: ObjectPermission,
) -> Result<ObjectPermissionEntry, Error> {
    let ObjectPermission {
        object_permission_id,
        mcp_servers,
        mcp_access_groups,
        mcp_tool_permissions,
        vector_stores,
        agents,
        agent_access_groups,
        models,
        blocked_tools,
        mcp_toolsets,
        search_tools,
        mcp_tool_search_enabled,
        mcp_tool_search_ranking,
        mcp_tool_search_embedding_model,
        skills,
        mcp_auth_profiles,
    } = row;
    Ok(ObjectPermissionEntry {
        object_permission_id,
        mcp_servers: Some(mcp_servers),
        mcp_access_groups: Some(mcp_access_groups),
        mcp_tool_permissions: nullable("mcp_tool_permissions", mcp_tool_permissions.as_ref())?,
        vector_stores: Some(vector_stores),
        agents: Some(agents),
        agent_access_groups: Some(agent_access_groups),
        models: Some(models),
        mcp_toolsets: Some(mcp_toolsets),
        blocked_tools: Some(blocked_tools),
        search_tools: Some(search_tools),
        mcp_tool_search_enabled,
        mcp_tool_search_ranking,
        mcp_tool_search_embedding_model,
        skills: Some(skills),
        apps: None,
        services: None,
        mcp_auth_profiles: grants(mcp_auth_profiles.as_ref()),
        unread: Vec::new(),
    })
}

fn grants(raw: Option<&RawJson>) -> ProfileGrants {
    match raw.map(|raw| json::loads(raw.get())) {
        None => ProfileGrants::Absent,
        Some(Ok(value)) => match ProfileGrants::from(&value) {
            ProfileGrants::Empty => ProfileGrants::Absent,
            grants => grants,
        },
        Some(Err(_)) => ProfileGrants::Unreadable,
    }
}

#[cfg(test)]
mod tests {
    use litellm_python_compat::MAX_DEPTH;
    use litellm_redis_store::auth_cache::ProfileGrants;
    use litellm_repositories::RawJson;
    use rstest::rstest;
    use serde_json::value::RawValue;

    use super::grants;

    #[rstest]
    #[case::json_null("null".to_owned(), ProfileGrants::Absent)]
    #[case::too_deep(
        format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1)),
        ProfileGrants::Unreadable
    )]
    fn grants_reads_a_stored_column(#[case] text: String, #[case] expected: ProfileGrants) {
        let raw = RawJson(RawValue::from_string(text).expect("valid JSON"));

        assert_eq!(grants(Some(&raw)), expected);
    }
}
