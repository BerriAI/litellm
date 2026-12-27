use super::queries;
use crate::Database;

pub struct AppGroupRepository {
    database: Database,
}

impl AppGroupRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_app_group_id(
        &self,
        app_group_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_AppGroupTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_app_group_id(db, app_group_id).await
                    })
            })
            .await
    }
}
