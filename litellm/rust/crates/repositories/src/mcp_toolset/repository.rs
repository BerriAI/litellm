use super::queries;
use crate::Database;

pub struct McpToolsetRepository {
    database: Database,
}

impl McpToolsetRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_toolset_id(
        &self,
        toolset_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_MCPToolsetTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_toolset_id(db, toolset_id).await
                    })
            })
            .await
    }

    pub async fn first_record_by_toolset_name(
        &self,
        toolset_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_MCPToolsetTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_toolset_name(db, toolset_name).await
                    })
            })
            .await
    }

    pub async fn delete_by_toolset_id(
        &self,
        toolset_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_MCPToolsetTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_toolset_id(db, toolset_id).await,
                )
            })
            .await
    }
}
