use super::queries;
use crate::Database;

pub struct DailyTagSpendRepository {
    database: Database,
}

impl DailyTagSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn upsert_daily_tag(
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
                    async |db| queries::upsert_daily_tag(db, rows).await,
                )
            })
            .await
    }
    pub async fn tag_activity(
        &self,
        api_keys: Option<&[String]>,
        start_date: Option<&str>,
        end_date: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyTagSpend"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::tag_activity(db, api_keys, start_date, end_date).await
                    })
            })
            .await
    }
    pub async fn deprecation_tags(
        &self,
        api_keys: &[String],
        model: &str,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_DailyTagSpend"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::deprecation_tags(db, api_keys, model, start, end).await
                    })
            })
            .await
    }
    pub async fn daily_active_users(
        &self,
        start: &str,
        end: &str,
        tags: &[String],
        pattern: Option<&str>,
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
                    async |db| queries::daily_active_users(db, start, end, tags, pattern).await,
                )
            })
            .await
    }

    pub async fn monthly_active_users(
        &self,
        input: MonthlyActiveUsersParams<'_>,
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
                    async |db| queries::monthly_active_users(db, input).await,
                )
            })
            .await
    }

    pub async fn usage_by_tag(
        &self,
        start: &str,
        end: &str,
        tags: &[String],
        pattern: Option<&str>,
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
                    async |db| queries::usage_by_tag(db, start, end, tags, pattern).await,
                )
            })
            .await
    }

    pub async fn weekly_active_users(
        &self,
        input: WeeklyActiveUsersParams<'_>,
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
                    async |db| queries::weekly_active_users(db, input).await,
                )
            })
            .await
    }

    pub async fn distinct_user_agent_tags(
        &self,
        max_tags: i32,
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
                    async |db| queries::distinct_user_agent_tags(db, max_tags).await,
                )
            })
            .await
    }

    pub async fn usage_for_selected_tags(
        &self,
        start: &str,
        end: &str,
        tags: &[String],
        pattern: Option<&str>,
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
                        queries::usage_for_selected_tags(db, start, end, tags, pattern).await
                    },
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct MonthlyActiveUsersParams<'a> {
    pub start: &'a str,
    pub end: &'a str,
    pub tags: &'a [String],
    pub pattern: Option<&'a str>,
    pub periods: i32,
}

#[derive(Clone, Copy)]
pub struct WeeklyActiveUsersParams<'a> {
    pub start: &'a str,
    pub end: &'a str,
    pub tags: &'a [String],
    pub pattern: Option<&'a str>,
    pub periods: i32,
}
