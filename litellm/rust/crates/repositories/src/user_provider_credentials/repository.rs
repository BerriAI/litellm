use super::queries;
use crate::Database;

pub struct UserProviderCredentialsRepository {
    database: Database,
}

impl UserProviderCredentialsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_credential_name(
        &self,
        credential_name: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_credential_name(db, credential_name).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn records_by_credential_name_in_and_user_id(
        &self,
        credential_name_in: &[String],
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_credential_name_in_and_user_id(
                            db,
                            credential_name_in,
                            user_id,
                        )
                        .await
                    })
            })
            .await
    }
}
