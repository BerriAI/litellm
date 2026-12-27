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
    pub async fn record_by_subscription_account_id(
        &self,
        subscription_account_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SubscriptionAccountTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_subscription_account_id(db, subscription_account_id)
                            .await
                    })
            })
            .await
    }

    pub async fn insert_account(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_SubscriptionAccountTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_account(db, values).await,
                )
            })
            .await
    }

    pub async fn change_fee(
        &self,
        subscription_account_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SubscriptionAccountTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_fee(db, subscription_account_id, changes).await,
                )
            })
            .await
    }

    pub async fn remove_account(
        &self,
        subscription_account_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_SubscriptionAccountTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_account(db, subscription_account_id).await,
                )
            })
            .await
    }
}
