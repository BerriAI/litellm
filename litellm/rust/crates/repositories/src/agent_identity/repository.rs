//! The agent identity repository: records that a managed agent authenticated.

use litellm_db::Call;

use super::queries;
use crate::database::DefaultSchema;
use crate::{Database, Side};

const UPDATE_MANY_AGENT_IDENTITIES: Call = Call {
    call_type: "update_many",
    table: Some("LiteLLM_AgentIdentity"),
    operation: Some("update"),
};

/// Writes `LiteLLM_AgentIdentity`.
pub struct AgentIdentityRepository {
    database: Database,
}

impl AgentIdentityRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Stamps the identity of `agent_id` as authenticated now. False when the identity is no longer the active
    /// one at `revision`, or its agent is disabled or no longer identity managed, so nothing was recorded.
    pub async fn record_authentication(
        &self,
        agent_id: &str,
        revision: &str,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(UPDATE_MANY_AGENT_IDENTITIES, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::record_authentication(db, agent_id, revision).await
                    })
            })
            .await
    }
    pub async fn record_by_provider_and_tenant_id_and_client_id(
        &self,
        provider: &str,
        tenant_id: &str,
        client_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AgentIdentity"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_provider_and_tenant_id_and_client_id(
                            db, provider, tenant_id, client_id,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn record_by_provider_and_tenant_id_and_workload_principal_id(
        &self,
        provider: &str,
        tenant_id: &str,
        workload_principal_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AgentIdentity"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_provider_and_tenant_id_and_workload_principal_id(
                            db,
                            provider,
                            tenant_id,
                            workload_principal_id,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn bind_agent_identity(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_AgentIdentity"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::bind_agent_identity(db, insert_values, changes).await,
                )
            })
            .await
    }

    pub async fn deactivate_binding(
        &self,
        agent_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_AgentIdentity"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::deactivate_binding(db, agent_id, changes).await,
                )
            })
            .await
    }
}
