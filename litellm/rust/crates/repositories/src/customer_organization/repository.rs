use super::queries;
use crate::Database;

pub struct CustomerOrganizationRepository {
    database: Database,
}

impl CustomerOrganizationRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_customer_org_id_with_budget(
        &self,
        customer_org_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerOrganizationTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_customer_org_id_with_budget(db, customer_org_id).await
                    })
            })
            .await
    }

    pub async fn count_records_by_budget_template_ids_has(
        &self,
        budget_template_ids_has: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerOrganizationTable"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_budget_template_ids_has(
                            db,
                            budget_template_ids_has,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_budget_id(
        &self,
        budget_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerOrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_budget_id(db, budget_id).await
                    })
            })
            .await
    }

    pub async fn records_by_alias_take(
        &self,
        alias: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerOrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_alias_take(db, alias, take).await
                    })
            })
            .await
    }
}
