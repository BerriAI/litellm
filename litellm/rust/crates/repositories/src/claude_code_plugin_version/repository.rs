use super::queries;
use crate::Database;

pub struct ClaudeCodePluginVersionRepository {
    database: Database,
}

impl ClaudeCodePluginVersionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn snapshot_plugin(
        &self,
        values: &serde_json::value::RawValue,
        content: Option<&[u8]>,
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ClaudeCodePluginVersion"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::snapshot_plugin(db, values, content).await,
                )
            })
            .await
    }

    pub async fn published_snapshot_count(
        &self,
        plugin_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_ClaudeCodePluginVersion"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::published_snapshot_count(db, plugin_id).await
                    })
            })
            .await
    }

    pub async fn published_version(
        &self,
        plugin_id: &str,
        enabled: bool,
        version_id: &str,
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
                    async |db| queries::published_version(db, plugin_id, enabled, version_id).await,
                )
            })
            .await
    }

    pub async fn published_versions(
        &self,
        plugin_id: &str,
        enabled: bool,
        page_size: i64,
        page_offset: i64,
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
                    async |db| {
                        queries::published_versions(db, plugin_id, enabled, page_size, page_offset)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn archive_version(
        &self,
        version_id: &str,
        plugin_id: &str,
        enabled: bool,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ClaudeCodePluginVersion"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::archive_version(db, version_id, plugin_id, enabled).await
                    })
            })
            .await
    }
}
