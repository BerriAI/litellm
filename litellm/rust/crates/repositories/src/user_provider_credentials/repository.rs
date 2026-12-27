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

    pub async fn delete_rows_by_user_id_and_credential_name_and_provider(
        &self,
        user_id: &str,
        credential_name: &str,
        provider: &str,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_rows_by_user_id_and_credential_name_and_provider(
                            db,
                            user_id,
                            credential_name,
                            provider,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_rows_by_user_id_and_credential_name(
        &self,
        user_id: &str,
        credential_name: &str,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_rows_by_user_id_and_credential_name(
                            db,
                            user_id,
                            credential_name,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_rows_by_credential_name(
        &self,
        credential_name: &str,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_credential_name(db, credential_name).await,
                )
            })
            .await
    }

    pub async fn upsert_user_credential(
        &self,
        user_id: &str,
        credential_name: &str,
        provider: &str,
        credential_b64: &str,
        new_credential_b64: &str,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_user_credential(
                            db,
                            user_id,
                            credential_name,
                            provider,
                            credential_b64,
                            new_credential_b64,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn record_by_user_id_and_credential_name(
        &self,
        user_id: &str,
        credential_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_UserProviderCredentials"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id_and_credential_name(db, user_id, credential_name)
                            .await
                    })
            })
            .await
    }
}
