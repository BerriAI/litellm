use super::queries;
use crate::Database;

pub struct ClaudeCodePluginDownloadRepository {
    database: Database,
}

impl ClaudeCodePluginDownloadRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn count_records_by_plugin_id(
        &self,
        plugin_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_ClaudeCodePluginDownload"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_plugin_id(db, plugin_id).await
                    })
            })
            .await
    }
}
