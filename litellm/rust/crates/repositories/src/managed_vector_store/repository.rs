use super::queries;
use crate::Database;

pub struct ManagedVectorStoreRepository {
    database: Database,
}

impl ManagedVectorStoreRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn first_record_by_unified_resource_id(
        &self,
        unified_resource_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ManagedVectorStoreTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_unified_resource_id(db, unified_resource_id).await
                    })
            })
            .await
    }

    pub async fn delete_by_unified_resource_id(
        &self,
        unified_resource_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ManagedVectorStoreTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_by_unified_resource_id(db, unified_resource_id).await
                    },
                )
            })
            .await
    }

    pub async fn visible_resources(
        &self,
        input: VisibleResourcesParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedVectorStoreTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::visible_resources(db, input).await
                    })
            })
            .await
    }

    pub async fn store_resource(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ManagedVectorStoreTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::store_resource(db, values).await,
                )
            })
            .await
    }
    pub async fn repoint_store_owner(
        &self,
        previous_owner: &str,
        new_owner: &str,
    ) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::repoint_store_owner(db, previous_owner, new_owner).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct VisibleResourcesParams<'a> {
    pub admin: bool,
    pub creator: Option<&'a str>,
    pub team: Option<&'a str>,
    pub cursor: Option<&'a str>,
    pub filters: Option<&'a serde_json::value::RawValue>,
    pub take: i64,
}
