use super::queries;
use crate::Database;

pub struct ClaudeCodePluginRepository {
    database: Database,
}

impl ClaudeCodePluginRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_name(
        &self,
        name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_name(db, name).await
                    })
            })
            .await
    }

    pub async fn records_by_enabled(
        &self,
        enabled: bool,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_enabled(db, enabled).await
                    })
            })
            .await
    }
}
