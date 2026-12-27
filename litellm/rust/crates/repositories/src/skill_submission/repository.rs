use super::queries;
use crate::Database;

pub struct SkillSubmissionRepository {
    database: Database,
}

impl SkillSubmissionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn scan_result(
        &self,
        submission_id: &str,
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
                    async |db| queries::scan_result(db, submission_id).await,
                )
            })
            .await
    }
    pub async fn lock_submission_quota(
        &self,
        owner: &str,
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
                    async |db| queries::lock_submission_quota(db, owner).await,
                )
            })
            .await
    }

    pub async fn pending_usage(
        &self,
        owner: &str,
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
                    async |db| queries::pending_usage(db, owner).await,
                )
            })
            .await
    }

    pub async fn lock_submission_scan(
        &self,
        submission_id: &str,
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
                    async |db| queries::lock_submission_scan(db, submission_id).await,
                )
            })
            .await
    }

    pub async fn visible_submission(
        &self,
        submission_id: &str,
        submitted_by: Option<&str>,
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
                    async |db| queries::visible_submission(db, submission_id, submitted_by).await,
                )
            })
            .await
    }

    pub async fn visible_submissions(
        &self,
        submitted_by: Option<&str>,
        status: Option<&str>,
        page_size: i64,
        page_offset: i64,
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
                    async |db| {
                        queries::visible_submissions(
                            db,
                            submitted_by,
                            status,
                            page_size,
                            page_offset,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn lock_submission(
        &self,
        submission_id: &str,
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
                    async |db| queries::lock_submission(db, submission_id).await,
                )
            })
            .await
    }

    pub async fn record_by_id(
        &self,
        id_value: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SkillSubmission"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_id(db, id_value).await
                    })
            })
            .await
    }

    pub async fn owned_submission(
        &self,
        submission_id: &str,
        submitted_by: Option<&str>,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_SkillSubmission"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::owned_submission(db, submission_id, submitted_by).await
                    })
            })
            .await
    }

    pub async fn edit_submission(
        &self,
        record_id: &str,
        changes: &serde_json::value::RawValue,
        archive_content: Option<&[u8]>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SkillSubmission"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::edit_submission(db, record_id, changes, archive_content).await
                    },
                )
            })
            .await
    }

    pub async fn submit_plugin(
        &self,
        values: &serde_json::value::RawValue,
        archive_content: Option<&[u8]>,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_SkillSubmission"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::submit_plugin(db, values, archive_content).await,
                )
            })
            .await
    }

    pub async fn withdraw_submission(
        &self,
        record_id: &str,
        changes: &serde_json::value::RawValue,
        archive_content: Option<&[u8]>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SkillSubmission"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::withdraw_submission(db, record_id, changes, archive_content).await
                    },
                )
            })
            .await
    }

    pub async fn store_scan(
        &self,
        record_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SkillSubmission"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::store_scan(db, record_id, changes).await,
                )
            })
            .await
    }

    pub async fn review_submission(
        &self,
        record_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SkillSubmission"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::review_submission(db, record_id, changes).await,
                )
            })
            .await
    }
}
