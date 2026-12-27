use super::queries;
use crate::Database;

pub struct ManagedFileContentRepository {
    database: Database,
}

impl ManagedFileContentRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_id(
        &self,
        id_value: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ManagedFileContentTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_id(db, id_value).await
                    })
            })
            .await
    }

    pub async fn delete_by_id(
        &self,
        id_value: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ManagedFileContentTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_id(db, id_value).await,
                )
            })
            .await
    }

    pub async fn insert_record(&self, content: &[u8]) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ManagedFileContentTable"),
            operation: Some("create"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_record(db, content).await,
                )
            })
            .await
    }
}
