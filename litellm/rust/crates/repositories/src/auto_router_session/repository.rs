use super::queries;
use crate::Database;

pub struct AutoRouterSessionRepository {
    database: Database,
}

impl AutoRouterSessionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn first_record_by_api_key_and_session_id_by_last_turn_at_desc(
        &self,
        api_key: &str,
        session_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_AutoRouterSession"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_api_key_and_session_id_by_last_turn_at_desc(
                            db, api_key, session_id,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn record_turn(&self, input: RecordTurnParams<'_>) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::record_turn(db, input).await,
                )
            })
            .await
    }

    pub async fn record_user_turn(
        &self,
        input: RecordUserTurnParams<'_>,
    ) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::record_user_turn(db, input).await,
                )
            })
            .await
    }
    pub async fn benchmarks(
        &self,
        input: BenchmarksParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::benchmarks(db, input).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct RecordTurnParams<'a> {
    pub api_key: &'a str,
    pub session_id: &'a str,
    pub router_name: &'a str,
    pub router_type: &'a str,
    pub model: &'a str,
    pub turn_at: &'a str,
    pub total_tokens: i64,
    pub spend: f64,
    pub saved_spend: f64,
    pub classifier_cost: f64,
    pub covered: i32,
    pub cache_hit: i32,
    pub cache_ttl_seconds: Option<i32>,
    pub cache_touched: i32,
    pub tier: Option<&'a str>,
    pub baseline_model: Option<&'a str>,
    pub savings_estimated_turns: i32,
    pub savings_estimated_actual_spend: f64,
    pub savings_estimated_saved_spend: f64,
    pub user_id: &'a str,
    pub token_counts_recorded: i32,
}

#[derive(Clone, Copy)]
pub struct RecordUserTurnParams<'a> {
    pub api_key: &'a str,
    pub session_id: &'a str,
    pub router_name: &'a str,
    pub router_type: &'a str,
    pub model: &'a str,
    pub turn_at: &'a str,
    pub total_tokens: i64,
    pub spend: f64,
    pub saved_spend: f64,
    pub classifier_cost: f64,
    pub covered: i32,
    pub cache_hit: i32,
    pub cache_ttl_seconds: Option<i32>,
    pub cache_touched: i32,
    pub tier: Option<&'a str>,
    pub baseline_model: Option<&'a str>,
    pub savings_estimated_turns: i32,
    pub savings_estimated_actual_spend: f64,
    pub savings_estimated_saved_spend: f64,
    pub user_id: &'a str,
    pub token_counts_recorded: i32,
}

#[derive(Clone, Copy)]
pub struct BenchmarksParams<'a> {
    pub start: chrono::DateTime<chrono::Utc>,
    pub end: chrono::DateTime<chrono::Utc>,
    pub api_key: Option<&'a str>,
    pub user_id: Option<&'a str>,
    pub first_day: &'a str,
    pub last_day: &'a str,
}
