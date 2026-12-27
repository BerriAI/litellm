use super::queries;
use crate::Database;

pub struct SpendLogToolIndexRepository {
    database: Database,
}

impl SpendLogToolIndexRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn count_tool_usage(
        &self,
        tool_name: &str,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_SpendLogToolIndex"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_tool_usage(db, tool_name, start, end).await
                    })
            })
            .await
    }

    pub async fn tool_usage(
        &self,
        tool_name: &str,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SpendLogToolIndex"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::tool_usage(db, tool_name, start, end, take, skip).await
                    })
            })
            .await
    }
    pub async fn index_tools(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_SpendLogToolIndex"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::index_tools(db, rows).await,
                )
            })
            .await
    }
}
