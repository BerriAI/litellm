use super::queries;
use crate::Database;

pub struct AdaptiveRouterStateRepository {
    database: Database,
}

impl AdaptiveRouterStateRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_router_name(
        &self,
        router_name: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_AdaptiveRouterState"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_router_name(db, router_name).await
                    })
            })
            .await
    }
}
