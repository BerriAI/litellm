use super::queries;
use crate::Database;

pub struct McpUserCredentialsRepository {
    database: Database,
}

impl McpUserCredentialsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_user_id_and_server_id_in(
        &self,
        user_id: &str,
        server_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_and_server_id_in(db, user_id, server_id_in)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_server_id(
        &self,
        server_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_server_id(db, server_id).await
                    })
            })
            .await
    }

    pub async fn records_by_server_id_in(
        &self,
        server_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_server_id_in(db, server_id_in).await
                    })
            })
            .await
    }

    pub async fn delete_rows_by_user_id_and_server_id_and_credential_b64(
        &self,
        user_id: &str,
        server_id: &str,
        credential_b64: &str,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_rows_by_user_id_and_server_id_and_credential_b64(
                            db,
                            user_id,
                            server_id,
                            credential_b64,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn replace_credential_if_unchanged(
        &self,
        user_id: &str,
        server_id: &str,
        credential_b64: &str,
        new_credential_b64: &str,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::replace_credential_if_unchanged(
                            db,
                            user_id,
                            server_id,
                            credential_b64,
                            new_credential_b64,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn upsert_user_id_and_server_id_and_credential_b64(
        &self,
        user_id: &str,
        server_id: &str,
        credential_b64: &str,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_user_id_and_server_id_and_credential_b64(
                            db,
                            user_id,
                            server_id,
                            credential_b64,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn rotate_credential_if_unchanged(
        &self,
        user_id: &str,
        server_id: &str,
        credential_b64: &str,
        new_credential_b64: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::rotate_credential_if_unchanged(
                            db,
                            user_id,
                            server_id,
                            credential_b64,
                            new_credential_b64,
                            updated_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_by_user_id_and_server_id(
        &self,
        user_id: &str,
        server_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_by_user_id_and_server_id(db, user_id, server_id).await
                    },
                )
            })
            .await
    }

    pub async fn delete_rows_by_server_id_and_user_id_in(
        &self,
        server_id: &str,
        user_id_in: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::delete_rows_by_server_id_and_user_id_in(db, server_id, user_id_in)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn update_credential_b64_by_user_id_and_server_id(
        &self,
        user_id: &str,
        server_id: &str,
        credential_b64: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_credential_b64_by_user_id_and_server_id(
                            db,
                            user_id,
                            server_id,
                            credential_b64,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn record_by_user_id_and_server_id(
        &self,
        user_id: &str,
        server_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id_and_server_id(db, user_id, server_id).await
                    })
            })
            .await
    }
    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn remove_server_rows(&self, server_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_MCPUserCredentials"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_server_rows(db, server_id).await,
                )
            })
            .await
    }
}
