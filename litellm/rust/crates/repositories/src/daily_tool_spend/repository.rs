use super::queries;
use crate::Database;

pub struct DailyToolSpendRepository {
    database: Database,
}

impl DailyToolSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn add_daily_totals(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_DailyToolSpend"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::add_daily_totals(db, rows).await,
                )
            })
            .await
    }

    pub async fn top_tools(
        &self,
        start: &str,
        end: &str,
        take: i32,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyToolSpend"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::top_tools(db, start, end, take).await
                    })
            })
            .await
    }

    pub async fn daily_for_tools(
        &self,
        start: &str,
        end: &str,
        tools: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_DailyToolSpend"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::daily_for_tools(db, start, end, tools).await
                    })
            })
            .await
    }
}
