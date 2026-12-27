use super::queries;
use crate::Database;

pub struct RetiredAgentRepository {
    database: Database,
}

impl RetiredAgentRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn record_by_original_agent_id(
        &self,
        original_agent_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_RetiredAgent"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_original_agent_id(db, original_agent_id).await
                    })
            })
            .await
    }
}
