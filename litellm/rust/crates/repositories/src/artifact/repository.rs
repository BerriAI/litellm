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
    pub async fn lock_artifact(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::lock_artifact(db, artifact_id).await,
                )
            })
            .await
    }

    pub async fn artifact_with_shares(
        &self,
        artifact_id: &str,
        with_page: bool,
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
                        queries::artifact_with_shares(db, artifact_id, with_page).await
                    })
            })
            .await
    }

    pub async fn publish_artifact(
        &self,
        values: &serde_json::value::RawValue,
        recipients: Option<&[String]>,
        content: Option<&str>,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ArtifactTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::publish_artifact(db, values, recipients, content).await,
                )
            })
            .await
    }

    pub async fn edit_artifact(
        &self,
        artifact_id: &str,
        changes: &serde_json::value::RawValue,
        recipients: Option<&[String]>,
        content: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ArtifactTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::edit_artifact(db, artifact_id, changes, recipients, content).await
                    },
                )
            })
            .await
    }

    pub async fn visible_artifacts(
        &self,
        filters: &serde_json::value::RawValue,
        rules: &serde_json::value::RawValue,
        offset: i64,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ArtifactTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::visible_artifacts(db, filters, rules, offset, take).await
                    })
            })
            .await
    }
}
