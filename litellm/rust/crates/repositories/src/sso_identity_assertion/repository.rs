use super::queries;
use crate::Database;

pub struct SsoIdentityAssertionRepository {
    database: Database,
}

impl SsoIdentityAssertionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SSOIdentityAssertion"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SSOIdentityAssertion"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn upsert_user_id_and_assertion_b64(
        &self,
        user_id: &str,
        assertion_b64: &str,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_SSOIdentityAssertion"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_user_id_and_assertion_b64(db, user_id, assertion_b64).await
                    },
                )
            })
            .await
    }

    pub async fn update_assertion_b64_by_user_id(
        &self,
        user_id: &str,
        assertion_b64: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SSOIdentityAssertion"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_assertion_b64_by_user_id(db, user_id, assertion_b64).await
                    },
                )
            })
            .await
    }
}
