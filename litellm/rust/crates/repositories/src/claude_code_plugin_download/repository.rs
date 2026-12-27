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
    pub async fn download_history(
        &self,
        plugin_id: &str,
        before: Option<i64>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ClaudeCodePluginDownload"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::download_history(db, plugin_id, before, take).await
                    })
            })
            .await
    }

    pub async fn record_download(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ClaudeCodePluginDownload"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::record_download(db, values).await,
                )
            })
            .await
    }
}
