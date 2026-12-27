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
}
