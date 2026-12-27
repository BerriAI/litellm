use super::queries;
use crate::Database;

pub struct DeletedVerificationTokenRepository {
    database: Database,
}

impl DeletedVerificationTokenRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn first_record_by_token_by_deleted_at_desc(
        &self,
        token: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_DeletedVerificationToken"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_token_by_deleted_at_desc(db, token).await
                    })
            })
            .await
    }

    pub async fn first_record_by_key_id_by_deleted_at_asc(
        &self,
        key_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_DeletedVerificationToken"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_key_id_by_deleted_at_asc(db, key_id).await
                    })
            })
            .await
    }

    pub async fn records_by_token_in(
        &self,
        token_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_DeletedVerificationToken"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_token_in(db, token_in).await
                    })
            })
            .await
    }
    pub async fn deleted_digest_details(
        &self,
        digests: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::deleted_digest_details(db, digests).await,
                )
            })
            .await
    }
    pub async fn archive_keys(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_DeletedVerificationToken"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::archive_keys(db, rows).await,
                )
            })
            .await
    }
}
