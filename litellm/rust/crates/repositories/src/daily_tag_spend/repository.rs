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
}
