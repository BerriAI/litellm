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
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerBudgetIncreaseRequest"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_request_id(db, request_id).await
                    })
            })
            .await
    }

    pub async fn submit(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_CustomerBudgetIncreaseRequest"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::submit(db, values).await,
                )
            })
            .await
    }

    pub async fn matching_count(
        &self,
        status: Option<&str>,
        customer_member_id: Option<&str>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerBudgetIncreaseRequest"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_count(db, status, customer_member_id).await
                    })
            })
            .await
    }

    pub async fn matching_page(
        &self,
        status: Option<&str>,
        customer_member_id: Option<&str>,
        skip: i64,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerBudgetIncreaseRequest"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_page(db, status, customer_member_id, skip, take).await
                    })
            })
            .await
    }

    pub async fn claim_review(
        &self,
        request_id: &str,
        status: &str,
        reviewed_by: &str,
        reviewed_at: chrono::DateTime<chrono::Utc>,
        notes: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_CustomerBudgetIncreaseRequest"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::claim_review(
                            db,
                            request_id,
                            status,
                            reviewed_by,
                            reviewed_at,
                            notes,
                        )
                        .await
                    },
                )
            })
            .await
    }
}
