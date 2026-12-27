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
    pub async fn daily_metrics(
        &self,
        start: &str,
        end: &str,
        include_end: bool,
        guardrail_ids: Option<&[String]>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_DailyGuardrailMetrics"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::daily_metrics(db, start, end, include_end, guardrail_ids).await
                    })
            })
            .await
    }
}
