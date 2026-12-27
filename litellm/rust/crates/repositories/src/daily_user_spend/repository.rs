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
}

#[derive(Clone, Copy)]
pub struct KeysUsingModelParams<'a> {
    pub model: &'a str,
    pub start: &'a str,
    pub end: &'a str,
    pub offset: i64,
    pub take: i64,
}
