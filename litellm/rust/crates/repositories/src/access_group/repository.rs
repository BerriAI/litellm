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
}
