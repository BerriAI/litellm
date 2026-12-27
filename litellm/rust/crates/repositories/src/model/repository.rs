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
}
