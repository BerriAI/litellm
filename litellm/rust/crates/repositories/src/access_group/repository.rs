//! The access group repository: one `LiteLLM_AccessGroupTable` row, the access object that grants models, MCP
//! servers, agents, skills and vector stores to the teams and keys it names.

use litellm_db::Call;

use super::queries::{self, AccessGroup};
use crate::database::DefaultSchema;

use crate::{Database, Side};

const FIND_ACCESS_GROUP: Call = Call {
    call_type: "get_access_object",
    table: Some("LiteLLM_AccessGroupTable"),
    operation: Some("find_unique"),
};

/// Reads `LiteLLM_AccessGroupTable`.
pub struct AccessGroupRepository {
    database: Database,
}

impl AccessGroupRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The access group with id `access_group_id` read from `side`, or `None` when there is none.
    pub async fn find_by_access_group_id(
        &self,
        access_group_id: &str,
        side: Side,
    ) -> Result<Option<AccessGroup>, litellm_db::Error> {
        self.database
            .run(FIND_ACCESS_GROUP, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_access_group(db, access_group_id).await
                    })
            })
            .await
    }

    pub async fn record_by_access_group_id(
        &self,
        access_group_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AccessGroupTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_access_group_id(db, access_group_id).await
                    })
            })
            .await
    }

    pub async fn records_by_created_at_desc(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_AccessGroupTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_desc(db).await
                    })
            })
            .await
    }

    pub async fn records_by_access_group_id_in(
        &self,
        access_group_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_AccessGroupTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_access_group_id_in(db, access_group_id_in).await
                    })
            })
            .await
    }

    pub async fn record_by_access_group_name(
        &self,
        access_group_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AccessGroupTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_access_group_name(db, access_group_name).await
                    })
            })
            .await
    }
    pub async fn existing_groups(
        &self,
        group_ids: &[String],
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
                    async |db| queries::existing_groups(db, group_ids).await,
                )
            })
            .await
    }
    pub async fn drop_model_name(
        &self,
        model_name: &str,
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
                    async |db| queries::drop_model_name(db, model_name).await,
                )
            })
            .await
    }

    pub async fn replace_model_name(
        &self,
        previous: &str,
        replacement: &str,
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
                    async |db| queries::replace_model_name(db, previous, replacement).await,
                )
            })
            .await
    }

    pub async fn add_model_name(
        &self,
        previous: &str,
        replacement: &str,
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
                    async |db| queries::add_model_name(db, previous, replacement).await,
                )
            })
            .await
    }

    pub async fn drop_agent(
        &self,
        agent_id: &str,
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
                    async |db| queries::drop_agent(db, agent_id).await,
                )
            })
            .await
    }
    pub async fn drop_mcp_server(
        &self,
        identifiers: &[String],
        empty_marker: &str,
    ) -> Result<Vec<String>, litellm_db::Error> {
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
                    async |db| queries::drop_mcp_server(db, identifiers, empty_marker).await,
                )
            })
            .await
    }
    pub async fn conflicting_group_name(
        &self,
        group_id: &str,
        name: &str,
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
                    async |db| queries::conflicting_group_name(db, group_id, name).await,
                )
            })
            .await
    }

    pub async fn lock_changed_teams(
        &self,
        requested: &[String],
        group_id: &str,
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
                    async |db| queries::lock_changed_teams(db, requested, group_id).await,
                )
            })
            .await
    }

    pub async fn pin_group_assignment(
        &self,
        group_id: &str,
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
                    async |db| queries::pin_group_assignment(db, group_id).await,
                )
            })
            .await
    }

    pub async fn insert_group(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_AccessGroupTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_group(db, values).await,
                )
            })
            .await
    }

    pub async fn delete_group(&self, access_group_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_AccessGroupTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_group(db, access_group_id).await,
                )
            })
            .await
    }

    pub async fn change_group(
        &self,
        access_group_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_AccessGroupTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_group(db, access_group_id, changes).await,
                )
            })
            .await
    }

    pub async fn register_new_key(
        &self,
        key_token: &str,
        group_ids: &[String],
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
                    async |db| queries::register_new_key(db, key_token, group_ids).await,
                )
            })
            .await
    }

    pub async fn assign_key(
        &self,
        key_token: &str,
        group_ids: &[String],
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
                    async |db| queries::assign_key(db, key_token, group_ids).await,
                )
            })
            .await
    }

    pub async fn unassign_key(
        &self,
        key_token: &str,
        group_ids: &[String],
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
                    async |db| queries::unassign_key(db, key_token, group_ids).await,
                )
            })
            .await
    }

    pub async fn repoint_key(
        &self,
        previous_token: &str,
        new_token: &str,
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
                    async |db| queries::repoint_key(db, previous_token, new_token).await,
                )
            })
            .await
    }
    pub async fn affected_team_groups(
        &self,
        team_id: &str,
        desired: &[String],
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
                    async |db| queries::affected_team_groups(db, team_id, desired).await,
                )
            })
            .await
    }

    pub async fn lock_changed_groups(
        &self,
        group_ids: &[String],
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
                    async |db| queries::lock_changed_groups(db, group_ids).await,
                )
            })
            .await
    }

    pub async fn attach_team(
        &self,
        team_id: &str,
        group_ids: &[String],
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
                    async |db| queries::attach_team(db, team_id, group_ids).await,
                )
            })
            .await
    }

    pub async fn detach_group_team(
        &self,
        team_id: &str,
        group_ids: &[String],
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
                    async |db| queries::detach_group_team(db, team_id, group_ids).await,
                )
            })
            .await
    }
}
