use super::queries;
use crate::Database;

pub struct VerifiedSubjectRepository {
    database: Database,
}

impl VerifiedSubjectRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn record_by_issuer_and_tenant_id_and_oid(
        &self,
        issuer: &str,
        tenant_id: &str,
        oid: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_VerifiedSubject"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_issuer_and_tenant_id_and_oid(db, issuer, tenant_id, oid)
                            .await
                    })
            })
            .await
    }

    pub async fn enroll_interactive_human(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_VerifiedSubject"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::enroll_interactive_human(db, values).await,
                )
            })
            .await
    }
}
