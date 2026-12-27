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

    pub async fn delete_by_name(
        &self,
        name: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_name(db, name).await,
                )
            })
            .await
    }

    pub async fn update_enabled_and_updated_at_by_name(
        &self,
        name: &str,
        enabled: bool,
        updated_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_enabled_and_updated_at_by_name(
                            db, name, enabled, updated_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_manifest_json_and_updated_at_by_id_and_updated_at(
        &self,
        id_value: &str,
        updated_at: Option<chrono::DateTime<chrono::Utc>>,
        manifest_json: Option<&str>,
        new_updated_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_manifest_json_and_updated_at_by_id_and_updated_at(
                            db,
                            id_value,
                            updated_at,
                            manifest_json,
                            new_updated_at,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn plugin_download_counts(
        &self,
        plugin_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::plugin_download_counts(db, plugin_ids).await,
                )
            })
            .await
    }

    pub async fn increment_anonymous_downloads(
        &self,
        plugin_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::increment_anonymous_downloads(db, plugin_id).await,
                )
            })
            .await
    }
    pub async fn lock_publication(
        &self,
        name: &str,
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
                    async |db| queries::lock_publication(db, name).await,
                )
            })
            .await
    }

    pub async fn publish_plugin(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::publish_plugin(db, values).await,
                )
            })
            .await
    }

    pub async fn update_publication(
        &self,
        record_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_publication(db, record_id, changes).await,
                )
            })
            .await
    }

    pub async fn plugin_metadata(
        &self,
        enabled: Option<bool>,
        after: Option<&str>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::plugin_metadata(db, enabled, after, take).await
                    })
            })
            .await
    }
    pub async fn visible_plugins(
        &self,
        sees_private: bool,
        granted: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ClaudeCodePluginTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::visible_plugins(db, sees_private, granted).await
                    })
            })
            .await
    }
}
