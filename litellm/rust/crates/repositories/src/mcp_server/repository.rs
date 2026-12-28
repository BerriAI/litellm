//! The MCP server repository: what the proxy's MCP registry reads of the servers stored in its
//! database that changes what it logs of a request.

use litellm_db::Call;

use super::queries;
use crate::Database;
use crate::database::DefaultSchema;

const ANY_SERVER_FORWARDS_HEADERS: Call = Call {
    call_type: "any_server_forwards_headers",
    table: Some("LiteLLM_MCPServerTable"),
    operation: None,
};

/// Reads the MCP servers stored in the proxy's database.
pub struct McpServerRepository {
    database: Database,
}

impl McpServerRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Whether a stored server forwards a caller's header upstream through `extra_headers`, other
    /// than `authorization`, which `upstream_credential_headers` then drops from every logged copy
    /// of a request's headers.
    pub async fn any_server_forwards_headers(&self) -> Result<bool, litellm_db::Error> {
        self.database
            .run(ANY_SERVER_FORWARDS_HEADERS, || async {
                let mut session = self.database.writer_preferred_session().await?;
                session
                    .query(DefaultSchema::Public, async |db| {
                        queries::any_server_forwards_headers(db).await
                    })
                    .await
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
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

    pub async fn record_by_server_id(
        &self,
        server_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_server_id(db, server_id).await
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
            table: Some("LiteLLM_MCPServerTable"),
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

    pub async fn records_by_submitted_at_set_by_submitted_at_desc_take(
        &self,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_submitted_at_set_by_submitted_at_desc_take(db, take)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_auth_type_and_oauth2_flow_null(
        &self,
        auth_type: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_auth_type_and_oauth2_flow_null(db, auth_type).await
                    })
            })
            .await
    }

    pub async fn records_by_updated_by_and_auth_type_in(
        &self,
        updated_by: &str,
        auth_type_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_updated_by_and_auth_type_in(
                            db,
                            updated_by,
                            auth_type_in,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn first_record_by_auth_type(
        &self,
        auth_type: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_auth_type(db, auth_type).await
                    })
            })
            .await
    }

    pub async fn assign_missing_oauth_flow(
        &self,
        server_id_in: &[String],
        oauth2_flow: Option<&str>,
        updated_by: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::assign_missing_oauth_flow(
                            db,
                            server_id_in,
                            oauth2_flow,
                            updated_by,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn set_issuer(
        &self,
        server_id: &str,
        issuer: Option<&str>,
        updated_by: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_issuer(db, server_id, issuer, updated_by).await,
                )
            })
            .await
    }
    pub async fn stored_profiles(
        &self,
        server_ids: &[String],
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
                    async |db| queries::stored_profiles(db, server_ids).await,
                )
            })
            .await
    }

    pub async fn account_profile_columns(
        &self,
        server_ids: &[String],
    ) -> Result<Vec<(String, String)>, litellm_db::Error> {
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
                    async |db| queries::account_profile_columns(db, server_ids).await,
                )
            })
            .await
    }

    pub async fn stored_server_ids(
        &self,
        server_ids: &[String],
    ) -> Result<Vec<String>, litellm_db::Error> {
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
                    async |db| queries::stored_server_ids(db, server_ids).await,
                )
            })
            .await
    }

    pub async fn policy_fingerprint(
        &self,
        key_hash: Option<&str>,
        user_id: Option<&str>,
        pinned_team_id: Option<&str>,
        pinned_org_id: Option<&str>,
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
                        queries::policy_fingerprint(
                            db,
                            key_hash,
                            user_id,
                            pinned_team_id,
                            pinned_org_id,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn matching_identifiers(
        &self,
        identifiers: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_identifiers(db, identifiers).await
                    })
            })
            .await
    }
    pub async fn servers_for_groups(
        &self,
        groups: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::servers_for_groups(db, groups).await
                    })
            })
            .await
    }

    pub async fn lock_auth_profiles(
        &self,
        server_id: &str,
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
                    async |db| queries::lock_auth_profiles(db, server_id).await,
                )
            })
            .await
    }

    pub async fn save_auth_profiles(
        &self,
        profiles: &serde_json::value::RawValue,
        server_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::save_auth_profiles(db, profiles, server_id).await,
                )
            })
            .await
    }

    pub async fn saved_servers(
        &self,
        draft: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::saved_servers(db, draft).await
                    })
            })
            .await
    }

    pub async fn servers_by_status(
        &self,
        status: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::servers_by_status(db, status).await
                    })
            })
            .await
    }

    pub async fn servers_by_submitter(
        &self,
        submitted_by: &str,
        status: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::servers_by_submitter(db, submitted_by, status).await
                    })
            })
            .await
    }

    pub async fn recent_draft(
        &self,
        server_id: &str,
        status: &str,
        cutoff: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::recent_draft(db, server_id, status, cutoff).await
                    })
            })
            .await
    }

    pub async fn change_server(
        &self,
        server_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_server(db, server_id, changes).await,
                )
            })
            .await
    }

    pub async fn remove_server(
        &self,
        server_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_server(db, server_id).await,
                )
            })
            .await
    }

    pub async fn lock_server(&self, server_id: &str) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_server(db, server_id).await,
                )
            })
            .await
    }

    pub async fn lock_server_identifier(&self, lock_id: i64) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_server_identifier(db, lock_id).await,
                )
            })
            .await
    }

    pub async fn identifier_conflict(
        &self,
        draft: &str,
        exclude: Option<&str>,
        identifier: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::identifier_conflict(db, draft, exclude, identifier).await
                    })
            })
            .await
    }

    pub async fn change_matching_revision(
        &self,
        server_id: &str,
        changes: &serde_json::value::RawValue,
        expected_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::change_matching_revision(db, server_id, changes, expected_at).await
                    },
                )
            })
            .await
    }

    pub async fn create_server(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_server(db, values).await,
                )
            })
            .await
    }

    pub async fn runtime_servers(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_MCPServerTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::runtime_servers(db).await
                    })
            })
            .await
    }

    pub async fn granted_identifiers(
        &self,
        identifiers: &[String],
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
                    async |db| queries::granted_identifiers(db, identifiers).await,
                )
            })
            .await
    }

    pub async fn saved_server_names(
        &self,
        leaving_out: &str,
        draft: &str,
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
                    async |db| queries::saved_server_names(db, leaving_out, draft).await,
                )
            })
            .await
    }

    pub async fn servers_with_accounts(
        &self,
        server_ids: &[String],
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
                    async |db| queries::servers_with_accounts(db, server_ids).await,
                )
            })
            .await
    }
}
