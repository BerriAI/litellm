use super::queries;
use crate::Database;

pub struct ManagedVectorStoresRepository {
    database: Database,
}

impl ManagedVectorStoresRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_vector_store_id_in_take(
        &self,
        vector_store_id_in: &[String],
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_vector_store_id_in_take(db, vector_store_id_in, take)
                            .await
                    })
            })
            .await
    }

    pub async fn record_by_vector_store_id(
        &self,
        vector_store_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_vector_store_id(db, vector_store_id).await
                    })
            })
            .await
    }

    pub async fn records_by_vector_store_name_by_created_at_desc(
        &self,
        vector_store_name: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_vector_store_name_by_created_at_desc(
                            db,
                            vector_store_name,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_created_at_desc(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_desc(db).await
                    })
            })
            .await
    }

    pub async fn records_by_vector_store_id_in(
        &self,
        vector_store_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_vector_store_id_in(db, vector_store_id_in).await
                    })
            })
            .await
    }

    pub async fn update_vector_store_metadata_by_vector_store_id(
        &self,
        vector_store_id: &str,
        vector_store_metadata: Option<&serde_json::value::RawValue>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_vector_store_metadata_by_vector_store_id(
                            db,
                            vector_store_id,
                            vector_store_metadata,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_by_vector_store_id(
        &self,
        vector_store_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_vector_store_id(db, vector_store_id).await,
                )
            })
            .await
    }
    pub async fn insert_vector_store(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_vector_store(db, values).await,
                )
            })
            .await
    }

    pub async fn change_vector_store(
        &self,
        vector_store_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ManagedVectorStoresTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_vector_store(db, vector_store_id, changes).await,
                )
            })
            .await
    }
}
