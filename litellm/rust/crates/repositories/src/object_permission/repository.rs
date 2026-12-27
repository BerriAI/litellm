//! The object permission repository: one `LiteLLM_ObjectPermissionTable` row, the MCP, agent, vector store,
//! model, tool and skill grants a key, team, user, project or end user points at.

use litellm_db::Call;

use super::queries::{self, ObjectPermission};
use crate::database::DefaultSchema;

use crate::{Database, Side};

const FIND_OBJECT_PERMISSION: Call = Call {
    call_type: "get_object_permission",
    table: Some("LiteLLM_ObjectPermissionTable"),
    operation: Some("find_unique"),
};

/// Reads `LiteLLM_ObjectPermissionTable`.
pub struct ObjectPermissionRepository {
    database: Database,
}

impl ObjectPermissionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn has_app_grants(
        &self,
        object_permission_id: &str,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(FIND_OBJECT_PERMISSION, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::has_app_grants(db, object_permission_id).await
                    })
            })
            .await
    }

    /// The object permission with id `object_permission_id` read from `side`, or `None` when there is none.
    pub async fn find_by_object_permission_id(
        &self,
        object_permission_id: &str,
        side: Side,
    ) -> Result<Option<ObjectPermission>, litellm_db::Error> {
        self.database
            .run(FIND_OBJECT_PERMISSION, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_object_permission(db, object_permission_id).await
                    })
            })
            .await
    }
}
