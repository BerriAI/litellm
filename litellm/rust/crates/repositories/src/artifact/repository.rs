use super::queries;
use crate::Database;

pub struct ArtifactRepository {
    database: Database,
}

impl ArtifactRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn count_records_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_ArtifactTable"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn delete_by_artifact_id(
        &self,
        artifact_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ArtifactTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_artifact_id(db, artifact_id).await,
                )
            })
            .await
    }
    pub async fn record_by_artifact_id(
        &self,
        artifact_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ArtifactTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_artifact_id(db, artifact_id).await
                    })
            })
            .await
    }
}
