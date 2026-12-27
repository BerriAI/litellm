use super::queries;
use crate::Database;

pub struct AppGroupCustomerOrgRepository {
    database: Database,
}

impl AppGroupCustomerOrgRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn association(
        &self,
        app_group_id: &str,
        customer_org_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AppGroupCustomerOrgTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::association(db, app_group_id, customer_org_id).await
                    })
            })
            .await
    }

    pub async fn insert_association(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_AppGroupCustomerOrgTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_association(db, values).await,
                )
            })
            .await
    }

    pub async fn change_budget(
        &self,
        app_group_id: &str,
        customer_org_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_AppGroupCustomerOrgTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::change_budget(db, app_group_id, customer_org_id, changes).await
                    },
                )
            })
            .await
    }

    pub async fn page(
        &self,
        app_group_id: &str,
        skip: i64,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_AppGroupCustomerOrgTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::page(db, app_group_id, skip, take).await
                    })
            })
            .await
    }
    pub async fn record_by_app_group_id_and_customer_org_id(
        &self,
        app_group_id: &str,
        customer_org_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AppGroupCustomerOrgTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_app_group_id_and_customer_org_id(
                            db,
                            app_group_id,
                            customer_org_id,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        app_group_id: &str,
        customer_org_id: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_AppGroupCustomerOrgTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::increment_spend(db, app_group_id, customer_org_id, cost).await
                    },
                )
            })
            .await
    }
}
