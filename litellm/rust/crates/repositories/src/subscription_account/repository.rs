use super::queries;
use crate::Database;

pub struct SubscriptionAccountRepository {
    database: Database,
}

impl SubscriptionAccountRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn records_by_created_at_asc(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SubscriptionAccountTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_asc(db).await
                    })
            })
            .await
    }
}
