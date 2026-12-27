use super::queries;
use crate::Database;

pub struct AppCustomerMemberRepository {
    database: Database,
}

impl AppCustomerMemberRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn association(
        &self,
        app_id: &str,
        customer_member_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AppCustomerMemberTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::association(db, app_id, customer_member_id).await
                    })
            })
            .await
    }

    pub async fn save_association(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_AppCustomerMemberTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::save_association(db, insert_values, changes).await,
                )
            })
            .await
    }

    pub async fn lock_association(
        &self,
        app_id: &str,
        customer_member_id: &str,
    ) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_association(db, app_id, customer_member_id).await,
                )
            })
            .await
    }
    pub async fn record_by_app_id_and_customer_member_id(
        &self,
        app_id: &str,
        customer_member_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AppCustomerMemberTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_app_id_and_customer_member_id(
                            db,
                            app_id,
                            customer_member_id,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        app_id: &str,
        customer_member_id: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_AppCustomerMemberTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, app_id, customer_member_id, cost).await,
                )
            })
            .await
    }
}
