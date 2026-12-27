use super::queries;
use crate::Database;

pub struct BackgroundResponseSettlementRepository {
    database: Database,
}

impl BackgroundResponseSettlementRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn claim_response(&self, response_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_BackgroundResponseSettlement"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::claim_response(db, response_id).await,
                )
            })
            .await
    }

    pub async fn release_response(&self, response_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_BackgroundResponseSettlement"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::release_response(db, response_id).await,
                )
            })
            .await
    }
}
