use super::queries;
use crate::Database;

pub struct DeprecatedVerificationTokenRepository {
    database: Database,
}

impl DeprecatedVerificationTokenRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_token(
        &self,
        token: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_DeprecatedVerificationToken"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_token(db, token).await
                    })
            })
            .await
    }

    pub async fn delete_rows_by_revoke_at_lt(
        &self,
        revoke_at_lt: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_DeprecatedVerificationToken"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_revoke_at_lt(db, revoke_at_lt).await,
                )
            })
            .await
    }
    pub async fn save_grace_period(
        &self,
        old_token: &str,
        new_token: &str,
        revoke_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_DeprecatedVerificationToken"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::save_grace_period(db, old_token, new_token, revoke_at).await
                    },
                )
            })
            .await
    }
}
