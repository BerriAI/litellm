use super::queries;
use crate::Database;

pub struct DailyGuardrailUsageUnitsRepository {
    database: Database,
}

impl DailyGuardrailUsageUnitsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn daily_units(
        &self,
        start: &str,
        end: &str,
        guardrail_ids: Option<&[String]>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_DailyGuardrailUsageUnits"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::daily_units(db, start, end, guardrail_ids).await
                    })
            })
            .await
    }
}
