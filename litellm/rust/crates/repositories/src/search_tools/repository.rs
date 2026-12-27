use super::queries;
use crate::Database;

pub struct SearchToolsRepository {
    database: Database,
}

impl SearchToolsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_search_tool_id(
        &self,
        search_tool_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SearchToolsTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_search_tool_id(db, search_tool_id).await
                    })
            })
            .await
    }

    pub async fn records_by_created_at_desc(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SearchToolsTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_desc(db).await
                    })
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SearchToolsTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn insert_record(
        &self,
        search_tool_name: &str,
        litellm_params: &serde_json::value::RawValue,
        search_tool_info: Option<&serde_json::value::RawValue>,
        created_at: chrono::DateTime<chrono::Utc>,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_SearchToolsTable"),
            operation: Some("create"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::insert_record(
                            db,
                            search_tool_name,
                            litellm_params,
                            search_tool_info,
                            created_at,
                            updated_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_by_search_tool_id(
        &self,
        search_tool_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_SearchToolsTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_search_tool_id(db, search_tool_id).await,
                )
            })
            .await
    }

    pub async fn update_search_tool(
        &self,
        search_tool_id: &str,
        search_tool_name: &str,
        litellm_params: &serde_json::value::RawValue,
        search_tool_info: Option<&serde_json::value::RawValue>,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SearchToolsTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_search_tool(
                            db,
                            search_tool_id,
                            search_tool_name,
                            litellm_params,
                            search_tool_info,
                            updated_at,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn replace_stored_params(
        &self,
        search_tool_id: &str,
        expected: &str,
        replacement: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_SearchToolsTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::replace_stored_params(db, search_tool_id, expected, replacement)
                            .await
                    },
                )
            })
            .await
    }
}
