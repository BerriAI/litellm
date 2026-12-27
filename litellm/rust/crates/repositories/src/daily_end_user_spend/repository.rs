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
}
