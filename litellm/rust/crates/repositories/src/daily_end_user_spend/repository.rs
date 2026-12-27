use super::queries;
use crate::Database;

pub struct DailyEndUserSpendRepository {
    database: Database,
}

impl DailyEndUserSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn customers_for_key_defaults(
        &self,
        user_ids: &[String],
        budget_ids: &[String],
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
                    async |db| queries::customers_for_key_defaults(db, user_ids, budget_ids).await,
                )
            })
            .await
    }
    pub async fn upsert_daily_end_user(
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
                    async |db| queries::upsert_daily_end_user(db, rows).await,
                )
            })
            .await
    }
}
