use super::queries;
use crate::Database;

pub struct SpendLogDeliveryRepository {
    database: Database,
}

impl SpendLogDeliveryRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn has_delivery(
        &self,
        delivery_id: &str,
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
                    async |db| queries::has_delivery(db, delivery_id).await,
                )
            })
            .await
    }
}
