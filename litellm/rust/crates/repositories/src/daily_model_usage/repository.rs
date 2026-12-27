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
    pub async fn task_usage(
        &self,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyModelUsage"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::task_usage(db, start, end).await
                    })
            })
            .await
    }

    pub async fn deployment_usage(
        &self,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyModelUsage"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::deployment_usage(db, start, end).await
                    })
            })
            .await
    }

    pub async fn selected_daily_usage(
        &self,
        start: &str,
        end: &str,
        selected: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyModelUsage"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::selected_daily_usage(db, start, end, selected).await
                    })
            })
            .await
    }

    pub async fn daily_totals(
        &self,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyModelUsage"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::daily_totals(db, start, end).await
                    })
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
