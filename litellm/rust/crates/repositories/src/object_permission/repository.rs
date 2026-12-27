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

    pub async fn record_by_object_permission_id(
        &self,
        object_permission_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_object_permission_id(db, object_permission_id).await
                    })
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn records_by_blocked_tools_has_with_verification_tokens_and_teams(
        &self,
        blocked_tools_has: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_blocked_tools_has_with_verification_tokens_and_teams(
                            db,
                            blocked_tools_has,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn update_blocked_tools_by_object_permission_id(
        &self,
        object_permission_id: &str,
        blocked_tools: &[String],
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_blocked_tools_by_object_permission_id(
                            db,
                            object_permission_id,
                            blocked_tools,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_by_object_permission_id(
        &self,
        object_permission_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_by_object_permission_id(db, object_permission_id).await
                    },
                )
            })
            .await
    }
    pub async fn records_by_object_permission_id_in(
        &self,
        object_permission_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_object_permission_id_in(db, object_permission_id_in)
                            .await
                    })
            })
            .await
    }
}
