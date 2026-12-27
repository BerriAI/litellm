use super::queries;
use crate::Database;

pub struct ArtifactCommentRepository {
    database: Database,
}

impl ArtifactCommentRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn lock_threads(
        &self,
        artifact_id: &str,
        comment_ids: &[String],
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
                    async |db| queries::lock_threads(db, artifact_id, comment_ids).await,
                )
            })
            .await
    }

    pub async fn thread(
        &self,
        artifact_id: &str,
        comment_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::thread(db, artifact_id, comment_id).await
                    })
            })
            .await
    }

    pub async fn comment(
        &self,
        artifact_id: &str,
        comment_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::comment(db, artifact_id, comment_id).await
                    })
            })
            .await
    }

    pub async fn first_reply(
        &self,
        artifact_id: &str,
        parent_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_reply(db, artifact_id, parent_id).await
                    })
            })
            .await
    }

    pub async fn comment_count(
        &self,
        artifact_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::comment_count(db, artifact_id).await
                    })
            })
            .await
    }

    pub async fn insert_comment(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_comment(db, values).await,
                )
            })
            .await
    }

    pub async fn discussion(
        &self,
        artifact_id: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::discussion(db, artifact_id, take).await
                    })
            })
            .await
    }

    pub async fn clear_author_and_body(
        &self,
        artifact_id: &str,
        comment_id: &str,
        user_id: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::clear_author_and_body(db, artifact_id, comment_id, user_id).await
                    },
                )
            })
            .await
    }

    pub async fn delete_owned_comment(
        &self,
        artifact_id: &str,
        comment_id: &str,
        user_id: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_owned_comment(db, artifact_id, comment_id, user_id).await
                    },
                )
            })
            .await
    }

    pub async fn delete_empty_thread(
        &self,
        artifact_id: &str,
        comment_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_empty_thread(db, artifact_id, comment_id).await,
                )
            })
            .await
    }

    pub async fn set_resolved(
        &self,
        artifact_id: &str,
        comment_ids: &[String],
        resolved: bool,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_ArtifactCommentTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_resolved(db, artifact_id, comment_ids, resolved).await,
                )
            })
            .await
    }
}
