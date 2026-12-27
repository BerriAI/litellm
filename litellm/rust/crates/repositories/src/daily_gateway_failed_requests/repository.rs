use super::queries;
use crate::Database;

pub struct DailyGatewayFailedRequestsRepository {
    database: Database,
}

impl DailyGatewayFailedRequestsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn gateway_activity(
        &self,
        start_date: &str,
        end_date: &str,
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
                    async |db| queries::gateway_activity(db, start_date, end_date).await,
                )
            })
            .await
    }
}
