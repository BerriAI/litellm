use super::queries;
use crate::Database;

pub struct SsoConfigRepository {
    database: Database,
}

impl SsoConfigRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_id(
        &self,
        id_value: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SSOConfig"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_id(db, id_value).await
                    })
            })
            .await
    }

    pub async fn update_sso_settings_by_id(
        &self,
        id_value: &str,
        sso_settings: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_SSOConfig"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_sso_settings_by_id(db, id_value, sso_settings).await,
                )
            })
            .await
    }

    pub async fn upsert_id_and_sso_settings_with_replacement(
        &self,
        id_value: &str,
        sso_settings: &serde_json::value::RawValue,
        new_sso_settings: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_SSOConfig"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_id_and_sso_settings_with_replacement(
                            db,
                            id_value,
                            sso_settings,
                            new_sso_settings,
                        )
                        .await
                    },
                )
            })
            .await
    }
}
