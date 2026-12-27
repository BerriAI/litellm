use super::queries;
use crate::Database;

pub struct McpUserEnvVarsRepository {
    database: Database,
}

impl McpUserEnvVarsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn record_by_user_id_and_server_id(
        &self,
        user_id: &str,
        server_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_MCPUserEnvVars"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id_and_server_id(db, user_id, server_id).await
                    })
            })
            .await
    }
}
