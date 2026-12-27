use super::queries;
use crate::Database;

pub struct AdaptiveRouterSessionRepository {
    database: Database,
}

impl AdaptiveRouterSessionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn record_session_counters(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_AdaptiveRouterSession"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::record_session_counters(db, insert_values, changes).await,
                )
            })
            .await
    }
}
