use super::queries;
use crate::Database;

pub struct DailyPolicyMetricsRepository {
    database: Database,
}

impl DailyPolicyMetricsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn daily_metrics(
        &self,
        start: &str,
        end: &str,
        include_end: bool,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_DailyPolicyMetrics"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::daily_metrics(db, start, end, include_end).await
                    })
            })
            .await
    }
}
