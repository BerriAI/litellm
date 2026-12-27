use super::queries;
use crate::Database;

pub struct ModelAccessGroupBudgetRepository {
    database: Database,
}

impl ModelAccessGroupBudgetRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn record_by_access_group_name_with_budget(
        &self,
        access_group_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ModelAccessGroupBudgetTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_access_group_name_with_budget(db, access_group_name)
                            .await
                    })
            })
            .await
    }

    pub async fn records_with_budget(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ModelAccessGroupBudgetTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_with_budget(db).await
                    })
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        access_group_name: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ModelAccessGroupBudgetTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, access_group_name, cost).await,
                )
            })
            .await
    }
    pub async fn delete_by_access_group_name(
        &self,
        access_group_name: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ModelAccessGroupBudgetTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_access_group_name(db, access_group_name).await,
                )
            })
            .await
    }

    pub async fn upsert_budget(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_ModelAccessGroupBudgetTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_budget(db, insert_values, changes).await,
                )
            })
            .await
    }
    pub async fn rows_for_spend_reset(
        &self,
        budget_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ModelAccessGroupBudgetTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::rows_for_spend_reset(db, budget_ids).await
                    })
            })
            .await
    }

    pub async fn reset_linked_spend(
        &self,
        budgets: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ModelAccessGroupBudgetTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::reset_linked_spend(db, budgets).await,
                )
            })
            .await
    }

    pub async fn lock_reset_rows(&self, budget_ids: &[String]) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_reset_rows(db, budget_ids).await,
                )
            })
            .await
    }
}
