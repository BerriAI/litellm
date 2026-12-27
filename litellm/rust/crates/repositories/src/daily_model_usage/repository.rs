use super::queries;
use crate::Database;

pub struct DailyModelUsageRepository {
    database: Database,
}

impl DailyModelUsageRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn increment_usage(
        &self,
        input: IncrementModelUsageParams<'_>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_DailyModelUsage"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_usage(db, input).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct IncrementModelUsageParams<'a> {
    pub date: &'a str,
    pub model_group: &'a str,
    pub model: &'a str,
    pub custom_llm_provider: &'a str,
    pub task_type: &'a str,
    pub spend: f64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub request_count: i64,
    pub successful_requests: i64,
    pub failed_requests: i64,
    pub total_response_time_ms: i64,
    pub timed_requests: i64,
}
