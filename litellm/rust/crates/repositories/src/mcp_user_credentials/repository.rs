use super::queries;
use crate::Database;

pub struct McpUserCredentialsRepository {
    database: Database,
}

impl McpUserCredentialsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_user_id_and_server_id_in(
        &self,
        user_id: &str,
        server_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_and_server_id_in(db, user_id, server_id_in)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_server_id(
        &self,
        server_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_server_id(db, server_id).await
                    })
            })
            .await
    }

    pub async fn records_by_server_id_in(
        &self,
        server_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_server_id_in(db, server_id_in).await
                    })
            })
            .await
    }
}
