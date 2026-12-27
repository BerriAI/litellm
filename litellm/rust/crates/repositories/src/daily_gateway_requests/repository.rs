use super::queries;
use crate::Database;

pub struct DailyGatewayRequestsRepository {
    database: Database,
}

impl DailyGatewayRequestsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn add_route_counts(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: Some("LiteLLM_DailyGatewayRequests"),
            operation: Some("execute_raw"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::add_route_counts(db, rows).await,
                )
            })
            .await
    }
}
