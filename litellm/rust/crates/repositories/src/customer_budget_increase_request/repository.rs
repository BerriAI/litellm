use super::queries;
use crate::Database;

pub struct CustomerBudgetIncreaseRequestRepository {
    database: Database,
}

impl CustomerBudgetIncreaseRequestRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_request_id(
        &self,
        request_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerBudgetIncreaseRequest"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_request_id(db, request_id).await
                    })
            })
            .await
    }

    pub async fn count_records_by_customer_member_id_and_status(
        &self,
        customer_member_id: &str,
        status: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerBudgetIncreaseRequest"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_customer_member_id_and_status(
                            db,
                            customer_member_id,
                            status,
                        )
                        .await
                    })
            })
            .await
    }
}
