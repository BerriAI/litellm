use super::queries;
use crate::Database;

pub struct DailyGuardrailMetricsRepository {
    database: Database,
}

impl DailyGuardrailMetricsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn first_record_by_guardrail_id(
        &self,
        guardrail_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_DailyGuardrailMetrics"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_guardrail_id(db, guardrail_id).await
                    })
            })
            .await
    }
}
