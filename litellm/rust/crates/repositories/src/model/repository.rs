use super::queries;
use crate::Database;

pub struct ModelRepository {
    database: Database,
}

impl ModelRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_with_team(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ModelTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_with_team(db).await
                    })
            })
            .await
    }

    pub async fn update_model_aliases_by_id(
        &self,
        id_value: i32,
        model_aliases: Option<&serde_json::value::RawValue>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ModelTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_model_aliases_by_id(db, id_value, model_aliases).await
                    },
                )
            })
            .await
    }
}
