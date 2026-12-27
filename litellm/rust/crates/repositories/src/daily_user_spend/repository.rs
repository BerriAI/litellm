use super::queries;
use crate::Database;

pub struct DailyUserSpendRepository {
    database: Database,
}

impl DailyUserSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn upsert_daily_user(
        &self,
        rows: &serde_json::value::RawValue,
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
                    async |db| queries::upsert_daily_user(db, rows).await,
                )
            })
            .await
    }
    pub async fn keys_using_model(
        &self,
        input: KeysUsingModelParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyUserSpend"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::keys_using_model(db, input).await
                    })
            })
            .await
    }
    pub async fn owners_by_key(
        &self,
        keys: &[String],
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::owners_by_key(db, keys).await,
                )
            })
            .await
    }

    pub async fn captured_daily_totals(
        &self,
        start: &str,
        end: &str,
        providers: &[String],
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
                    async |db| queries::captured_daily_totals(db, start, end, providers).await,
                )
            })
            .await
    }

    pub async fn user_keys_in_window(
        &self,
        user_id: &str,
        first: &str,
        last: &str,
        take: i64,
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
                    async |db| queries::user_keys_in_window(db, user_id, first, last, take).await,
                )
            })
            .await
    }
    pub async fn user_alert_totals(
        &self,
        today: &str,
        month_start: &str,
        baseline_start: &str,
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
                    async |db| {
                        queries::user_alert_totals(db, today, month_start, baseline_start).await
                    },
                )
            })
            .await
    }

    pub async fn cloudzero_usage(
        &self,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        take: Option<i64>,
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
                    async |db| queries::cloudzero_usage(db, start, end, take).await,
                )
            })
            .await
    }

    pub async fn focus_usage(
        &self,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        take: Option<i64>,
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
                    async |db| queries::focus_usage(db, start, end, take).await,
                )
            })
            .await
    }
    pub async fn recorded_router_savings(
        &self,
        start: &str,
        end_day: &str,
        api_key: Option<&str>,
        user_id: Option<&str>,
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
                    async |db| {
                        queries::recorded_router_savings(db, start, end_day, api_key, user_id).await
                    },
                )
            })
            .await
    }
    pub async fn roi_by_user_day(
        &self,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyUserSpend"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::roi_by_user_day(db, start, end).await
                    })
            })
            .await
    }
    pub async fn usage_with_top_agent(
        &self,
        start: &str,
        end: &str,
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
                    async |db| queries::usage_with_top_agent(db, start, end).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct KeysUsingModelParams<'a> {
    pub model: &'a str,
    pub start: &'a str,
    pub end: &'a str,
    pub offset: i64,
    pub take: i64,
}
