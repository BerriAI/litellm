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
        match self
            .database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_guardrail_id(db, guardrail_id).await
                    })
            })
            .await
        {
            Err(error) if error.sqlstate().as_deref() == Some("42703") => {
                const CALL: litellm_db::Call = litellm_db::Call {
                    call_type: "query_raw",
                    table: None,
                    operation: None,
                };
                self.database
                    .run(CALL, || {
                        self.database.query(
                            side,
                            crate::database::DefaultSchema::SearchPath,
                            async |db| queries::first_counts(db, guardrail_id).await,
                        )
                    })
                    .await
            }
            result => result,
        }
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
        match self
            .database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::daily_metrics(db, start, end, include_end, guardrail_ids).await
                    })
            })
            .await
        {
            Err(error) if error.sqlstate().as_deref() == Some("42703") => {
                const CALL: litellm_db::Call = litellm_db::Call {
                    call_type: "query_raw",
                    table: None,
                    operation: None,
                };
                self.database
                    .run(CALL, || {
                        self.database.query(
                            side,
                            crate::database::DefaultSchema::SearchPath,
                            async |db| {
                                queries::daily_counts(db, start, end, include_end, guardrail_ids)
                                    .await
                            },
                        )
                    })
                    .await
            }
            result => result,
        }
    }
    pub async fn add_counts(&self, input: AddCountsParams<'_>) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::add_counts(db, input).await,
                )
            })
            .await
    }

    pub async fn add_timed_counts(
        &self,
        input: AddTimedCountsParams<'_>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_DailyGuardrailMetrics"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::add_timed_counts(db, input).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct AddCountsParams<'a> {
    pub guardrail_id: &'a str,
    pub date: &'a str,
    pub requests_evaluated: i64,
    pub passed_count: i64,
    pub blocked_count: i64,
    pub flagged_count: i64,
}

#[derive(Clone, Copy)]
pub struct AddTimedCountsParams<'a> {
    pub guardrail_id: &'a str,
    pub date: &'a str,
    pub requests_evaluated: i64,
    pub passed_count: i64,
    pub blocked_count: i64,
    pub flagged_count: i64,
    pub total_latency_ms: f64,
    pub latency_count: i64,
}
