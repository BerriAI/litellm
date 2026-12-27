use super::queries;
use crate::Database;

pub struct ClaudeCodePluginUploadRepository {
    database: Database,
}

impl ClaudeCodePluginUploadRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn upload_archive(
        &self,
        plugin_name: &str,
        content: &[u8],
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ClaudeCodePluginUpload"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upload_archive(db, plugin_name, content).await,
                )
            })
            .await
    }

    pub async fn replace_archive(
        &self,
        plugin_name: &str,
        content: &[u8],
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_ClaudeCodePluginUpload"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::replace_archive(db, plugin_name, content).await,
                )
            })
            .await
    }

    pub async fn record_by_plugin_name(
        &self,
        plugin_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ClaudeCodePluginUpload"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_plugin_name(db, plugin_name).await
                    })
            })
            .await
    }

    pub async fn remove_archive(&self, plugin_name: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_ClaudeCodePluginUpload"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_archive(db, plugin_name).await,
                )
            })
            .await
    }

    pub async fn active_archive(
        &self,
        name: &str,
        plugin_id: &str,
        manifest: Option<&str>,
        enabled: bool,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ClaudeCodePluginUpload"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::active_archive(db, name, plugin_id, manifest, enabled).await
                    })
            })
            .await
    }
}
