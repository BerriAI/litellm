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
    pub async fn lock_permission_for_agent_grant(
        &self,
        permission_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_permission_for_agent_grant(db, permission_id).await,
                )
            })
            .await
    }

    pub async fn create_agent_grant(
        &self,
        permission_id: &str,
        agent_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::create_agent_grant(db, permission_id, agent_id).await,
                )
            })
            .await
    }

    pub async fn append_agent_grant(
        &self,
        agent_id: &str,
        permission_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::append_agent_grant(db, agent_id, permission_id).await,
                )
            })
            .await
    }

    pub async fn create_permissions(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_permissions(db, values).await,
                )
            })
            .await
    }

    pub async fn edit_permissions(
        &self,
        object_permission_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::edit_permissions(db, object_permission_id, changes).await,
                )
            })
            .await
    }
    pub async fn permissions_for_agents(
        &self,
        agent_ids: &[String],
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
                        queries::permissions_for_agents(db, agent_ids).await
                    })
            })
            .await
    }

    pub async fn replace_agent_grants(
        &self,
        permission_id: &str,
        snapshot: &[String],
        translated: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::replace_agent_grants(db, permission_id, snapshot, translated).await
                    },
                )
            })
            .await
    }
    pub async fn insert_permission(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_permission(db, values).await,
                )
            })
            .await
    }

    pub async fn change_permission(
        &self,
        object_permission_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_permission(db, object_permission_id, changes).await,
                )
            })
            .await
    }

    pub async fn upsert_permission(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_ObjectPermissionTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_permission(db, insert_values, changes).await,
                )
            })
            .await
    }
    pub async fn write_profile_grants(
        &self,
        grants: &serde_json::value::RawValue,
        permission_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::write_profile_grants(db, grants, permission_id).await,
                )
            })
            .await
    }
}
