use super::queries;
use crate::Database;

pub struct RetiredAgentIdentityRepository {
    database: Database,
}

impl RetiredAgentIdentityRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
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
            table: Some("LiteLLM_RetiredAgentIdentity"),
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
    pub async fn remember_agent_identity(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_RetiredAgentIdentity"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remember_agent_identity(db, values).await,
                )
            })
            .await
    }
}
