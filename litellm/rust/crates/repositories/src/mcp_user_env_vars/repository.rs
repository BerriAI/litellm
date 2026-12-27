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
    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserEnvVars"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_and_server_id_in(
        &self,
        user_id: &str,
        server_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserEnvVars"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_and_server_id_in(db, user_id, server_id_in)
                            .await
                    })
            })
            .await
    }

    pub async fn remove_server_rows(&self, server_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_MCPUserEnvVars"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_server_rows(db, server_id).await,
                )
            })
            .await
    }

    pub async fn remove_env_vars(
        &self,
        user_id: &str,
        server_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_MCPUserEnvVars"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_env_vars(db, user_id, server_id).await,
                )
            })
            .await
    }

    pub async fn merge_env_vars(
        &self,
        user_id: &str,
        server_id: &str,
        contents: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_MCPUserEnvVars"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::merge_env_vars(db, user_id, server_id, contents).await,
                )
            })
            .await
    }

    pub async fn rotate_env_vars(
        &self,
        user_id: &str,
        server_id: &str,
        contents: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_MCPUserEnvVars"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::rotate_env_vars(db, user_id, server_id, contents).await,
                )
            })
            .await
    }
}
