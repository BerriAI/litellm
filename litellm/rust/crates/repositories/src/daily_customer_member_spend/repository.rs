use super::queries;
use crate::Database;

pub struct DailyCustomerMemberSpendRepository {
    database: Database,
}

impl DailyCustomerMemberSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn upsert_daily_customer_member(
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
                    async |db| queries::upsert_daily_customer_member(db, rows).await,
                )
            })
            .await
    }
}
