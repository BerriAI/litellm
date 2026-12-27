use super::queries;
use crate::Database;

pub struct ConfigOverridesRepository {
    database: Database,
}

impl ConfigOverridesRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_config_type(
        &self,
        config_type: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ConfigOverrides"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_config_type(db, config_type).await
                    })
            })
            .await
    }

    pub async fn upsert_config_type_and_config_value(
        &self,
        config_type: &str,
        config_value: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_ConfigOverrides"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_config_type_and_config_value(db, config_type, config_value)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn delete_by_config_type(
        &self,
        config_type: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ConfigOverrides"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_config_type(db, config_type).await,
                )
            })
            .await
    }
}
